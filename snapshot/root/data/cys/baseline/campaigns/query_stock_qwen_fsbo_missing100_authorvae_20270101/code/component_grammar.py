"""Token-trie decoding of canonical AliasesCodec component merges.

The grammar permits any active left/right component pair and operators 1..3.
It carries the left representative forward, as the codec's encoder does.
This constrains structure only; novelty and SQL performance are checked later.
"""
import json


class ComponentGrammar:
    def __init__(self, tokenizer, aliases, prompt_length, eos):
        self.tokenizer = tokenizer
        self.offset = prompt_length
        self.eos = eos
        self.roots = tuple(sorted((int(a['table_id']), int(a['alias'])) for a in aliases))
        if len(self.roots) < 2 or len(set(self.roots)) != len(self.roots):
            raise ValueError('Expected at least two distinct query aliases')
        self.states = {}
        first = {}
        node = first
        for token in self.encode('{"plan":['):
            node = node.setdefault(token, {})
        node[None] = (self.roots, ())
        self.cache = {(): first}

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if self.tokenizer.decode(ids) != text:
            raise ValueError('Grammar segment does not round-trip through the tokenizer')
        return ids

    def state(self, roots, group):
        key = roots, group
        if key in self.states:
            return self.states[key]
        if len(roots) == 1:
            result = {self.eos: {self.eos: {}}}
            self.states[key] = result
            return result
        position = len(group)
        if position == 0:
            choices = sorted({t for t, a in roots})
        elif position == 1:
            choices = [a for t, a in roots if t == group[0]]
        elif position == 2:
            choices = sorted({t for t, a in roots if (t, a) != group[:2]})
        elif position == 3:
            choices = [a for t, a in roots if t == group[2] and (t, a) != group[:2]]
        else:
            choices = [1, 2, 3]
        trie = {}
        self.states[key] = trie
        for value in choices:
            complete = group + (value,)
            if position == 4:
                remaining = tuple(r for r in roots if r != complete[2:4])
                suffix = ']}' if len(remaining) == 1 else ','
                destination = remaining, ()
            else:
                suffix = ','
                destination = roots, complete
            node = trie
            for token in self.encode(str(value) + suffix):
                node = node.setdefault(token, {})
            if node:
                raise ValueError('Ambiguous grammar token path')
            node[None] = destination
        return trie

    def expand(self, node):
        if None in node:
            if len(node) != 1:
                raise ValueError('Ambiguous grammar segment boundary')
            return self.state(*node[None])
        return node

    def __call__(self, batch_id, input_ids):
        suffix = tuple(input_ids[self.offset:].tolist())
        if suffix not in self.cache:
            # Generation normally extends by one token; replay also supports probes.
            prefix = ()
            node = self.cache[prefix]
            for token in suffix:
                next_prefix = prefix + (token,)
                if next_prefix in self.cache:
                    node = self.cache[next_prefix]
                else:
                    node = self.expand(node)
                    if token not in node:
                        raise ValueError('Generated tokens left the query grammar')
                    node = node[token]
                    self.cache[next_prefix] = node
                prefix = next_prefix
        return list(self.expand(self.cache[suffix]))


def from_messages(tokenizer, messages, prompt_length, eos):
    context = json.loads(messages[-1]['content'])
    return ComponentGrammar(tokenizer, context['current_task']['constraints']['aliases'],
                            prompt_length, eos)

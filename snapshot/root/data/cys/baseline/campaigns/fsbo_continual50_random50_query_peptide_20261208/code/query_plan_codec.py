"""Stable native-plan token order without changing join-tree semantics.

The native encoder sorts independent joins only by their minimum table name.
Repeated-table queries can tie; Python set ordering then differs by process.
Use the native tree's stable hash to resolve those ties deterministically.
"""
from pathlib import Path

def canonical_context(native,task):
    from query_fsbo_eval import canonical_context as native_context
    context,_,crossjoin=native_context(Path(native),task)
    from codec.codec import AliasesCodec
    codec=AliasesCodec(context.all_tables)
    def canonical(plan):
        tree=codec.decode(context.query_tables,list(plan))
        remaining=tree.all_branches()
        encoded={leaf:[(codec.table_name_to_symbol(leaf.table),leaf.alias)] for leaf in tree.all_leaves()}
        out=[]
        while remaining:
            for node in sorted(remaining,key=lambda t:(min(t.tables()),t.stable_hash())):
                if node.left not in encoded or node.right not in encoded:continue
                left,right=encoded[node.left],encoded[node.right]
                encoded[node]=left+right
                out.extend([left[0][0],left[0][1],right[0][0],right[0][1],node.op.value])
                remaining.remove(node);break
            else:raise ValueError('Invalid join tree')
        if not tree.equal(codec.decode(context.query_tables,list(out))):
            raise ValueError('Canonicalization changed the executed join tree')
        return out
    return context,canonical,crossjoin

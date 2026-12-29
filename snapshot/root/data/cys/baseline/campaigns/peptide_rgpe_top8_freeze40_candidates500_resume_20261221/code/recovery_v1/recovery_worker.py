from guard import verify
verify()
import screening
from stable_screen import shortlist
screening.shortlist = shortlist
import worker
worker.main()

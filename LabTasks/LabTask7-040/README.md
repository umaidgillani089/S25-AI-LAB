# Campus Helpdesk Assistant

## Requirements
Python 3.8 or later. No external packages.

## Run
    python campus_helpdesk.py          # interactive; type exit to quit
    python campus_helpdesk.py --demo   # five sample queries
    python campus_helpdesk.py --demo > sample_outputs.txt   # save outputs

## Files
- campus_helpdesk.py: the program
- sample_outputs.txt: captured demo output
- Report (PEAS table and concept mapping): submitted alongside

## Limitations
English keyword matching only; no spelling correction. Weak or tied matches go to the
Front Desk. The services and responses are illustrative, not real university policy.

## Credits
BFS and PEAS are standard textbook concepts (Russell & Norvig, *Artificial
Intelligence: A Modern Approach*). Only the Python standard library is used.
Code and documentation were drafted with help from Claude (Anthropic).

import sys,runpy,os; A=os.path.expanduser('~/.cache/fsc-aaf/'); sys.path[:0]=[A,os.path.expanduser('~/.cache/fsc-vctk')]
sys.argv=['x',open(A+'listen3.json').read()]; runpy.run_path(A+'listen3.py'); runpy.run_path(A+'run3.py')

"""Human evaluation of a k-NN coverage run: a person judges, photo by photo, whether the synthetic
set covers a reference photo, seeing the synthetic images the run itself finds nearest; the run's
own covered/uncovered decision is then scored against those answers (recall of uncovered photos).

evalset.py holds the run's photos, their nearest synthetic rows and the answers; server.py and
page.html the labelling page; score.py the scoring; cli.py the `coverage-eval` command.
"""

# Clustering iris flowers by petal size

EECE 5644, Assignment 07. K-means on the sklearn iris set using petal length and
petal width, with the two sepal columns dropped. Checks whether scaling helps and
reads the optimal k off an elbow plot.

`answers.pdf` has the three answers. `iris_petal_kmeans.py` produces every number
and figure in it.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python iris_petal_kmeans.py
```

Runs in a few seconds and writes three figures into `figures/`.

## Answers

**Scaling does not help.** Both features are already in cm, their variances differ
by 5.36:1, and they correlate at r = 0.963. Standardising moves 6 of 150 flowers
and leaves ARI at 0.8857. On all four features it drops ARI from 0.7302 to 0.6201.
The script uses raw centimetres.

**The elbow sits at k = 3.** The third cluster buys 9.99 points of variance, the
fourth buys 2.16. k = 2 is the sharper bend, since splitting off setosa alone takes
84.3% of the variance, but it leaves 15.7% unexplained and the third cluster clears
most of that.

**k = 3 recovers the species**, 144/150 correct (96.0%), ARI 0.886. Setosa
separates perfectly. The 6 errors all sit on the versicolor/virginica border.

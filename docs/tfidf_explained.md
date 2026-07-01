# How TF-IDF Ranking Works

TF-IDF stands for Term Frequency-Inverse Document Frequency. It is a numerical
statistic that reflects how important a word is to a document within a
collection. It is the classic weighting scheme behind sparse keyword retrieval.

## Term frequency

Term frequency counts how often a term appears in a document. A word that
appears many times in a document is assumed to be more descriptive of that
document's content than a word that appears once.

## Inverse document frequency

Inverse document frequency down-weights terms that appear in many documents.
Words like "the" or "data" that occur everywhere carry little discriminating
power, so they receive a low IDF weight. Rare words that appear in only a few
documents receive a high IDF weight because their presence is a strong signal.
A smoothed IDF adds one to the document counts to avoid division by zero and to
keep every weight positive.

## Cosine similarity

Once each document and the query are represented as TF-IDF vectors, their
relevance is measured with cosine similarity: the dot product of the two
vectors after each has been normalised to unit length. Cosine similarity
ranges from zero, meaning no shared terms, to one, meaning identical term
distributions. Because it compares the direction of the vectors rather than
their magnitude, it is not biased toward longer documents.

## Strengths and limits

TF-IDF is fast, interpretable, and needs no training data or GPUs, which makes
it an excellent default for small and medium corpora. Its main limitation is
that it matches exact tokens: it cannot tell that "car" and "automobile" mean
the same thing. For semantic matching you would layer dense embeddings on top.

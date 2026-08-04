from nltk.util import bigrams, trigrams
import numpy as np
import pandas as pd
from math import prod

corpus = [
    ["<s>", "Your", "dress", "looks", "colorful", "and", "brand", "new", "</s>"],
    ["<s>", "Your", "dress", "looks", "shabby", "and", "informal", "</s>"]
]

vocab = sorted(set(word for sentence in corpus for word in sentence))

print("=" * 60)
print("VOCABULARY")
print("=" * 60)

print(vocab)

V = len(vocab)
print("\nVocabulary Size =", V)

word_to_index = {word: idx for idx, word in enumerate(vocab)}

count_matrix = np.zeros((V, V), dtype=int)

for sentence in corpus:
    for w1, w2 in bigrams(sentence):

        row = word_to_index[w1]
        col = word_to_index[w2]

        count_matrix[row][col] += 1

print("\n" + "=" * 60)
print("BIGRAM COUNT MATRIX")
print("=" * 60)

count_df = pd.DataFrame(
    count_matrix,
    index=vocab,
    columns=vocab
)

count_df["Row Total"] = count_df.sum(axis=1)

print(count_df)

prob_matrix = np.zeros((V, V))

for i in range(V):

    row_total = count_matrix[i].sum()
    denominator = row_total + V

    for j in range(V):

        numerator = count_matrix[i][j] + 1

        prob_matrix[i][j] = numerator / denominator

print("\n" + "=" * 60)
print("BIGRAM PROBABILITY MATRIX")
print("=" * 60)

prob_df = pd.DataFrame(
    np.round(prob_matrix, 3),
    index=vocab,
    columns=vocab
)

print(prob_df)

test_sentence = [
    "<s>",
    "Your",
    "dress",
    "looks",
    "informal",
    "</s>"
]

print("\n" + "=" * 60)
print("TEST SENTENCE")
print("=" * 60)

print(" ".join(test_sentence))

print("\n" + "=" * 60)
print("BIGRAM TRANSITION PROBABILITIES")
print("=" * 60)

bigram_probs = []

for w1, w2 in bigrams(test_sentence):

    p = prob_matrix[word_to_index[w1]][word_to_index[w2]]

    bigram_probs.append(p)

    print(f"P({w2} | {w1}) = {p:.4f}")

bigram_sentence_probability = prod(bigram_probs)

print("\nBigram Sentence Probability =", bigram_sentence_probability)

N = len(test_sentence) - 1

bigram_perplexity = (1 / bigram_sentence_probability) ** (1 / N)

print("Bigram Perplexity =", bigram_perplexity)

trigram_count = {}

for sentence in corpus:

    for w1, w2, w3 in trigrams(sentence):

        history = (w1, w2)

        if history not in trigram_count:
            trigram_count[history] = {}

        trigram_count[history][w3] = (
            trigram_count[history].get(w3, 0) + 1
        )

print("\n" + "=" * 60)
print("TRIGRAM COUNT TABLE")
print("=" * 60)

for history, words in trigram_count.items():
    print(history, "->", words)

trigram_prob = {}

for history, next_words in trigram_count.items():

    total = sum(next_words.values())

    trigram_prob[history] = {}

    for word in vocab:

        count = next_words.get(word, 0)

        trigram_prob[history][word] = (count + 1) / (total + V)

print("\n" + "=" * 60)
print("TRIGRAM PROBABILITY TABLE")
print("=" * 60)

for history, probs in trigram_prob.items():

    print("\nHistory =", history)

    for word in vocab:

        print(
            f"P({word} | {history}) = {probs[word]:.4f}"
        )

print("\n" + "=" * 60)
print("TRIGRAM TRANSITION PROBABILITIES")
print("=" * 60)

tri_probs = []

for w1, w2, w3 in trigrams(test_sentence):

    history = (w1, w2)

    if history in trigram_prob:

        p = trigram_prob[history][w3]

    else:
        # unseen history
        p = 1 / V

    tri_probs.append(p)

    print(f"P({w3} | {w1}, {w2}) = {p:.4f}")

tri_sentence_probability = prod(tri_probs)

print("\nTrigram Sentence Probability =", tri_sentence_probability)

N = len(test_sentence) - 2

tri_perplexity = (1 / tri_sentence_probability) ** (1 / N)

print("Trigram Perplexity =", tri_perplexity)

print("\n" + "=" * 60)
print("PROGRAM COMPLETED")
print("=" * 60)
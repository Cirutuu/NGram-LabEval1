# N-Gram Language Model using Python

A Python implementation of **Bigram** and **Trigram Language Models** with **Laplace (Add-1) Smoothing**, **Sentence Probability**, and **Perplexity** calculation using NLTK, NumPy, and Pandas. The program builds language models from a given corpus and evaluates the probability of a test sentence. :contentReference[oaicite:0]{index=0}

---

## Features

- Builds a vocabulary from the corpus.
- Constructs a **Bigram Count Matrix**.
- Computes **Bigram Probability Matrix** using Laplace Smoothing.
- Calculates:
  - Sentence Probability
  - Perplexity
- Constructs a **Trigram Count Table**.
- Computes **Trigram Probability Table**.
- Calculates:
  - Trigram Sentence Probability
  - Trigram Perplexity
- Well-structured output suitable for NLP laboratory experiments. :contentReference[oaicite:1]{index=1}

---

## Technologies Used

- Python 3
- NLTK
- NumPy
- Pandas

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Cirutuu/NGram-LabEval1.git
cd NGram-LabEval1
```

Install the required packages:

```bash
pip install nltk numpy pandas
```

---

## Run the Program

```bash
python NGram.py
```

---

## Program Workflow

```
Corpus
   │
   ▼
Vocabulary Generation
   │
   ▼
Bigram Count Matrix
   │
   ▼
Laplace (Add-1) Smoothing
   │
   ▼
Bigram Probability Matrix
   │
   ▼
Sentence Probability
   │
   ▼
Bigram Perplexity
   │
   ▼
Trigram Count Table
   │
   ▼
Trigram Probability Table
   │
   ▼
Sentence Probability
   │
   ▼
Trigram Perplexity
```

---

## Concepts Covered

- N-Grams
- Bigram Language Model
- Trigram Language Model
- Vocabulary Generation
- Bigram Count Matrix
- Laplace (Add-1) Smoothing
- Conditional Probability
- Sentence Probability
- Perplexity
- Statistical Language Models

---

## Sample Corpus

```text
<s> Your dress looks colorful and brand new </s>

<s> Your dress looks shabby and informal </s>
```

The program builds Bigram and Trigram models from the above corpus and evaluates a test sentence by computing transition probabilities and perplexity. :contentReference[oaicite:2]{index=2}

---

## Learning Outcomes

- Understand the construction of N-Gram Language Models.
- Learn how Laplace Smoothing handles unseen word sequences.
- Calculate conditional probabilities for Bigram and Trigram models.
- Evaluate language models using Sentence Probability and Perplexity.
- Compare contextual prediction between Bigram and Trigram models.

---

## Author

**Adithyan A**

B.Tech Computer Science and Engineering  
Amrita Vishwa Vidyapeetham

---

## License

This project is intended for educational and academic purposes.

# ITAI-2373-Natural-Language-Processing

## Course Information

| | |
|---|---|
| Course | Natural Language Processing |
| Course Number | ITAI 2373 |
| Institution | Houston City College (HCC) |
| Program | Applied AI and Robotics |
| Semester | Fall 2026 |
| Credits | 3 |
| Instructor | Anna Devarakonda |

## Course Overview

This intermediate course explores how artificial intelligence processes, analyzes, understands, and generates human language in both text and speech. It combines foundational NLP concepts with hands-on experience using Python libraries, machine learning algorithms, pretrained language models, and real-world datasets.

This repository showcases my selected coursework and projects, including the development of NewsBot from a basic news analysis system into a more advanced NLP platform.

## Learning Objectives

- Understand the fundamentals of Natural Language Processing (NLP) and Natural Language Understanding (NLU).
- Explain the NLP pipeline and its applications in AI and robotics.
- Implement text preprocessing, feature extraction, and machine learning classifiers.
- Analyze language using part-of-speech tagging, parsing, semantic analysis, and topic modeling.
- Evaluate NLP systems using performance metrics and error analysis.
- Explore pretrained transformer models and conversational AI applications.
- Understand ethical concerns involving bias, fairness, privacy, and responsible AI development.

## Course Modules

| Module | Topic | Key Concepts |
|---|---|---|
| 1 | Introduction to NLP and NLU | NLP pipeline, applications, language modalities |
| 2 | Text Preprocessing and Cleaning | Tokenization, stop words, stemming, lemmatization |
| 3 | Introduction to Audio and Speech Processing | Acoustic features, spectrograms, MFCCs, ASR, TTS |
| 4 | Text Representation | Bag of Words, TF-IDF, word and sentence embeddings |
| 5 | Part-of-Speech Tagging | Grammatical tagging, ambiguity, tagging methods |
| 6 | Syntax, Parsing, and Semantic Analysis | Dependency parsing, constituency parsing, semantic roles |
| 7 | Sentiment and Emotion Analysis | Sentiment classification, emotion detection |
| 8 | Text Classification and Named Entity Recognition | Classification algorithms, NER, model evaluation |
| 9 | Topic Modeling | Latent Dirichlet Allocation (LDA), topic discovery |
| 10 | Language Models | N-grams, neural language models, transformers, BERT, GPT |
| 11 | Machine Translation | Translation approaches and quality evaluation |
| 12 | Conversational AI and NLU | Intent detection, dialogue management, chatbots, RAG concepts |
| 13 | Summarization and Question Answering | Extractive and abstractive summarization, QA systems |
| 14 | Course Review and Modern Trends | Multimodal NLP, prompt engineering, responsible AI |
| 15 | Final Project Work | System development, testing, documentation |
| 16 | Final Project Submission | Presentation, peer feedback, course review |

## Featured Projects

### NewsBot Intelligence System — Midterm Project

A Python-based NLP system that analyzes BBC news articles through topic classification, sentiment analysis, named entity recognition, and linguistic analysis.

- Compared Logistic Regression, Support Vector Machine, and Naive Bayes classifiers.
- Used TF-IDF to represent article text numerically.
- Achieved 97.22% held-out test accuracy with a tuned Logistic Regression classifier (280 out of 288 articles).
- Identified limitations in the integrated system when classifying short articles. The integrated system used the original classifier configuration, not the tuned model.

[View Midterm Project](./ITAI2373-NewsBot-Midterm/)

### NewsBot — Final Project

An extension of the midterm project that integrates advanced NLP techniques into a modular news analysis platform.

- Advanced content analysis and topic modeling.
- Text summarization and semantic search.
- Multilingual analysis and conversational interfaces.
- System integration, functional testing, and performance optimization.

<!-- Replace the folder path below if your final project uses a different name. -->
[View Final Project](./ITAI2373-NewsBot-Final/)

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| NLP and linguistic analysis | NLTK, spaCy |
| Machine learning | Scikit-learn |
| Data processing and visualization | Pandas, NumPy, Matplotlib |
| Advanced language technologies explored | Hugging Face Transformers, pretrained language models, sentence embeddings |
| Development environments | Google Colab, Jupyter Notebook |
| Version control | Git, GitHub |

## How to Explore This Repository

1. Select a featured project above.
2. Read its project README for the objectives, approach, results, and limitations.
3. Review the notebooks or source code and available evaluation outputs.
4. Follow the project-specific instructions for obtaining datasets, installing dependencies, and running the code.

## Key Takeaways

Through the NewsBot projects, I gained a better understanding of how different NLP techniques can work together in a single application. I also learned that high model accuracy does not always guarantee reliable results on new inputs. Testing, data quality, and understanding model limitations are important when developing AI systems.

## References and Attribution

- Course overview and module outline: Houston City College, ITAI 2373 Natural Language Processing syllabus, Fall 2026.
- Dataset, library, and project-specific references are provided in the individual project documentation.
- AI assistance: ChatGPT was used to help draft and organize this course README.


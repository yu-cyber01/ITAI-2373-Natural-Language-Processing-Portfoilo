# NewsBot Intelligence System – Final Project

## Project Overview

NewsBot is a Natural Language Processing (NLP) platform designed to process and analyze news articles. This final project expands the original midterm NewsBot by integrating advanced content analysis, language understanding, multilingual processing, and conversational features into a modular system.

The purpose of this project is to explore how different NLP techniques can work together to make news information easier to analyze, search, and understand.

## Project Objectives

- Classify news articles and analyze their content.
- Discover common topics using topic modeling.
- Analyze sentiment and summarize news articles.
- Support semantic search and article recommendations.
- Explore multilingual text processing and conversational interaction.
- Evaluate system functionality and performance.

## System Modules

| Module | Function |
| --- | --- |
| Advanced Content Analysis | News classification, sentiment analysis, and topic modeling using LDA and NMF. |
| Language Understanding and Generation | Text summarization, semantic search, and recommendations. |
| Multilingual Intelligence | Processing and analyzing content across languages. |
| Conversational Interface | Interacting with news content through natural language queries. |
| Performance Optimization | Caching repeated operations to reduce response time. |

## Approach

The project uses a modular Python architecture to separate different NLP tasks. This approach makes individual components easier to develop, test, maintain, and integrate into the overall NewsBot system.

### Topic Modeling

Latent Dirichlet Allocation (LDA) and Non-negative Matrix Factorization (NMF) were compared to evaluate their effectiveness in discovering topics within news articles.

### Text Summarization and Semantic Search

Summarization reduces the length of articles while aiming to preserve important information. Semantic search helps users discover relevant content based on meaning rather than relying only on exact keyword matches.

### System Integration and Testing

The individual modules were integrated into the NewsBot platform. Functional testing was used to evaluate the system, and caching was tested to measure improvements in response time.

## Dataset

<!-- TODO: Add the actual dataset name, source URL, number of articles, format, and preprocessing details. Include download and loading instructions. Do not upload large public datasets. -->

Dataset source and setup instructions should be documented here before portfolio submission.

## Technologies and Tools

- Python
- Natural Language Processing (NLP)
- LDA and NMF topic modeling
- Modular software development
- Functional testing and performance evaluation
- Caching

<!-- TODO: Add the exact libraries, pretrained models, and package versions used in the final implementation. -->

## Results and Evaluation

| Evaluation | Result |
| --- | --- |
| Functional testing | 33 out of 34 tests passed (97.06%) |
| Topic modeling | NMF outperformed LDA across five evaluation metrics |
| Text summarization | Average word reduction of 67.66% |
| Response time without cached result | 0.4174 seconds |
| Response time with cached result | 0.0006 seconds |

The functional test pass rate measures system functionality, not classification accuracy. The summarization result measures text length reduction, not factual accuracy or summary quality. The caching measurements describe the specific caching test rather than the response time of every system operation.

## Challenges and Lessons Learned

- Integrating multiple NLP components requires careful organization and testing.
- Different topic modeling methods can produce different results, making model comparison important.
- High evaluation scores should be interpreted carefully, particularly when there is a possibility of data leakage.
- Reducing article length does not necessarily guarantee that a summary preserves all important information.
- Caching can improve performance for repeated requests.
- Human review remains important when evaluating AI-generated outputs.

## Limitations and Future Improvements

- Investigate potential data leakage and validate classification performance using a properly separated test set.
- Investigate and resolve the remaining failed functional test.
- Evaluate summarization quality beyond word reduction.
- Expand testing across different news topics, languages, and article lengths.
- Evaluate response times across a wider range of requests.
- Continue improving usability, reliability, and maintainability.

## How to Run

1. Clone or download the final project repository.
2. Open the project in a Python development environment.
3. Install the dependencies required by the project.
4. Download and prepare the dataset according to the dataset instructions.
5. Configure any required models or environment settings.
6. Run the project's main application or notebook.
7. Review the generated results and run the available evaluation tests.

<!-- TODO: Replace these general steps with the exact installation command, entry-point filename, dataset path, and test commands from the actual repository. Never publish API keys or credentials. -->

## Project Resources

<!-- TODO: Add working relative links to the source code, technical documentation, executive summary, notebooks (if applicable), and results folder. -->

## Reflection

This project helped me understand how different NLP techniques can be combined into a more complete AI system. I learned that developing an AI application involves more than selecting a model. It also requires system integration, performance evaluation, testing, and understanding the limitations of the results. Compared to the midterm project, the final project provided more experience with advanced NLP techniques and modular system development.

## Project Status

Final course project. Further testing and improvements are possible.

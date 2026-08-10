# ACD Project

This work presents a novel implementation of Attention Contrastive Decoding (ACD), designed to mitigate hallucination phenomena in vision-language models. Our approach circumvents the coherence degradation often associated with contrastive mechanisms operating in the logits space, while simultaneously addressing the diversity constraints imposed by conventional penalty-based Contrastive Decoding (CD) methods. The proposed technique effectively balances factual accuracy and generative flexibility, thus enhancing the reliability of multimodal systems without compromising their expressive capabilities.

## Poster

<p align="center">
  <img src="assets/poster.jpg" alt="ACD project poster" width="100%">
</p>

[Download the original poster PDF](pptTemplate.pdf)

## Project Structure

```
acd/
├── eval/                           # Evaluation scripts directory
│   ├── llava1.5_chair.sh          # VCD inference script
│   └── infer_chair_temperature_scaled.sh  # +ACD inference script
├── inference_chair/                # Inference implementation code
├── CHAIR-eval/                     # CHAIR evaluation tools and data
│   └── eval.sh                     # Evaluation execution script
└── README.md                       # This document
└── checkpoints                     # checkpoints 
```

## Functionality Description



1. ACD Inference (Attention Contrastive Decoding)

Standalone script:
```
bash  eval/infer_chair_temperature_scaled.sh
```

2. VCD Inference (Visual Contrastive Decoding) for Comparison

Standalone script: 
```
eval/llava1.5_chair.sh
```


3. CHAIR Evaluation

Script: 
```
CHAIR-eval/eval.sh
```
Function: Evaluate the level of hallucinations in generated descriptions using the CHAIR (CHAIRs in Image captions) metric.

### Metrics:

- **CHAIRs**: Sentence-level hallucination ratio
- **CHAIRi**: Instance-level hallucination ratio
- **Recall**: The ratio of correctly identified items, typically reflecting how well the model retrieves relevant information.
- **len**: Average length of the generated descriptions (in terms of word count or token count).


## Usage Instructions
### Environment Setup
```bash
conda create -n acd python=3.10
conda activate acd
cd LLaVA
pip install -e .
```

Ensure that the required dependencies are installed:
```bash
pip install -r requirements.txt
```
### Dataset Preparation
1- Reference:
[CHAIR](https://github.com/yuezih/less-is-more/tree/main)

2- For convenience, I have uploaded the preprocessed dataset and annotations used to
 ```
/CHAIR-eval
```
### Checkpoint Preparation
llava-v1.5-7b [hugging face](https://huggingface.co/liuhaotian/llava-v1.5-7b)

### Running Inference

#### ACD Inference
```bash
cd eval
bash infer_chair_temperature_scaled.sh
```

#### VCD Inference for Comparison
```bash
cd eval
bash llava1.5_chair.sh
```



### Running Evaluation
```bash
cd CHAIR-eval
bash eval.sh
```


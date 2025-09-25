#!/usr/bin/env python3


import nltk
import sys
import os

def download_nltk_resources():

    
    required_resources = [
        'punkt',
        'punkt_tab', 
        'averaged_perceptron_tagger',
        'averaged_perceptron_tagger_eng',
        'wordnet',
        'omw-1.4',
        'stopwords'
    ]
    

    
    for resource in required_resources:
        try:
            print(f"{resource}")
            nltk.download(resource, quiet=True)
            print(f"✓ {resource} ")
        except Exception as e:
            print(f" {resource} : {e}")
  
    

    try:
        test_sentence = "This is a test sentence."
        
        tokens = nltk.word_tokenize(test_sentence)
        print(f" {tokens}")
        
        pos_tags = nltk.pos_tag(tokens)
        print(f" {pos_tags}")
    
        
    except Exception as e:
        print(f"{e}")
        return False
    
    return True

if __name__ == "__main__":
    success = download_nltk_resources()
    if success:
        print("\n🎉 ")
        sys.exit(0)
    else:
        print("\n❌ ")
        sys.exit(1)

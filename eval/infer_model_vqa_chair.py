#!/usr/bin/env python3

import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import sys


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path, KeywordsStoppingCriteria
from transformers.generation.stopping_criteria import StoppingCriteriaList

from AttnAdapter_voxel_adaptive import (AttnAdapter, set_acd_mode, set_noisy_inference_mode, 
                                       clear_noisy_cache, set_cd_alpha, reset_step, increment_step,
                                       set_acd_method, get_acd_method, get_cache_stats)
from PIL import Image
import math
from vcd_utils.vcd_add_noise import add_diffusion_noise


def acd_generate(model, tokenizer, input_ids, image_tensor, image_tensor_cd, cd_alpha, max_new_tokens=1024, stopping_criteria=None, generation_kwargs=None):
    """
    Improved ACD generation for CHAIR evaluation
    """

    set_acd_mode(True)
    set_cd_alpha(cd_alpha)
    set_noisy_inference_mode(True)
    clear_noisy_cache()
    reset_step()

    with torch.no_grad():
        model(
            input_ids=input_ids,
            images=image_tensor_cd.unsqueeze(0).half().cuda(),
            use_cache=False,
            return_dict=True
        )
    
    # Print cache statistics for debugging
    cache_stats = get_cache_stats()
    set_noisy_inference_mode(False)
    reset_step()
    
    # Prepare generation arguments
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "stopping_criteria": stopping_criteria
    }
    if generation_kwargs:
        gen_kwargs.update(generation_kwargs)
    
    # Use standard generation with ACD enabled
    output_ids = model.generate(
        input_ids,
        images=image_tensor.unsqueeze(0).half().cuda(),
        **gen_kwargs
    )
    
    # Reset ACD mode
    set_acd_mode(False)
    clear_noisy_cache()
    
    return output_ids


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model_chair(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)

    if args.use_cd:
        set_acd_method(args.acd_method)
        for i, layer in enumerate(model.model.layers):
            attn_adap = AttnAdapter(layer.self_attn.config, 1.0, 1.0, layer_idx=i)
            attn_adap.load_state_dict(layer.self_attn.state_dict())
            attn_adap = attn_adap.half().cuda()
            layer.self_attn = attn_adap
        
        print(f"ACD setup completed with method: {args.acd_method}")


    questions = []
    with open(os.path.expanduser(args.question_file), "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)

                question_data = {
                    "question_id": data["question_id"],
                    "image": data["image"],
                    "text": data["text"]
                }
                questions.append(question_data)
    
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    generation_kwargs = {
        "do_sample": True if args.temperature > 0 else False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
    }


    
    for line in tqdm(questions):
        idx = line["question_id"]
        image_file = line["image"]
        qs = line["text"]
        cur_prompt = qs
        
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        
        image_path = os.path.join(args.image_folder, image_file)
        
        if not os.path.exists(image_path):
            print(f"No {image_path}")
            continue
            
        image = Image.open(image_path).convert('RGB')
        image_tensor = process_images([image], image_processor, model.config)[0]

        # Prepare images for ACD
        if args.use_cd:
            image_tensor_cd = add_diffusion_noise(image_tensor, args.noise_step)
        else:
            image_tensor_cd = None

        # Setup stopping criteria (similar to POPE script)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = StoppingCriteriaList([KeywordsStoppingCriteria(keywords, tokenizer, input_ids)])

        with torch.inference_mode():
            if args.use_cd and image_tensor_cd is not None:
                # Use ACD generation
                output_ids = acd_generate(
                    model, tokenizer, input_ids, 
                    image_tensor, image_tensor_cd, 
                    args.cd_alpha, max_new_tokens=1024,
                    stopping_criteria=stopping_criteria,
                    generation_kwargs=generation_kwargs
                )


        try:
            # Get input token length for proper output extraction
            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            
            # Extract only the new tokens
            new_tokens = output_ids[:, input_token_len:]
            

            vocab_size = tokenizer.vocab_size
            new_tokens_clipped = new_tokens.clone()
            

            mask = new_tokens_clipped >= vocab_size
            if mask.any():

                new_tokens_clipped[mask] = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0
            
            outputs = tokenizer.batch_decode(new_tokens_clipped, skip_special_tokens=True)[0].strip()
            
        except (IndexError, ValueError) as e:
            try:
                input_token_len = input_ids.shape[1]
                new_tokens = output_ids[:, input_token_len:]
                valid_tokens = []
                for token_id in new_tokens[0]:
                    if 0 <= token_id < tokenizer.vocab_size:
                        valid_tokens.append(token_id.item())
                    else:
                        valid_tokens.append(tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0)
                
                outputs = tokenizer.decode(valid_tokens, skip_special_tokens=True).strip()
            except Exception as e2:
                outputs = "[ERROR: Failed to decode response]"

        # Clean up outputs (similar to POPE script)
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()

        ans_id = shortuuid.uuid()
        
        ans_file.write(json.dumps({
            "question_id": idx,
            "image_id": f"COCO_val2014_{image_file}" if not image_file.startswith("COCO_val2014_") else image_file,
            "prompt": cur_prompt,
            "text": outputs,
            "answer_id": ans_id,
            "model_id": model_name,
            "metadata": {
                "acd_method": args.acd_method if args.use_cd else "none",
                "cd_alpha": args.cd_alpha if args.use_cd else 0.0,
                "cd_beta": getattr(args, 'cd_beta', 0.0) if args.use_cd else 0.0,
                "noise_step": args.noise_step if args.use_cd else 0,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "num_beams": args.num_beams
            }
        }) + "\n")
        ans_file.flush()
    
    ans_file.close()
    print(f"CHAIR evaluation inference completed with ACD method: {args.acd_method if args.use_cd else 'none'}")
    print(f"Results saved to: {answers_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/ssd/cyj/VCD/VCD-master/experiments/checkpoints/llava-v1.5-7b")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--noise_step", type=int, default=500)
    parser.add_argument("--use_cd", action='store_true', default=False)
    parser.add_argument("--cd_alpha", type=float, default=1.0)
    parser.add_argument("--cd_beta", type=float, default=0.5)
    parser.add_argument("--acd_method", type=str, default="temperature_scaled",
                        choices=["adaptive", "temperature_scaled", "magnitude_scaled", "prob_subtract", "logit_subtract"])

    args = parser.parse_args()
    eval_model_chair(args)

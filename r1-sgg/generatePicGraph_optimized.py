import os
import json
import re
import torch
from tqdm import tqdm
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

INPUT_DIR = "/root/autodl-tmp/MRE-MI/dataset/images"
OUTPUT_DIR = "./img_struct_graph_v2"
MODEL_PATH = "/root/autodl-tmp/pre_models/R1-SGG-7B"

system_prompt = """You are a specialized Image Scene Graph Generator. 
Your ONLY task is to output a precise JSON structure following the user's schema. 
Do not include any conversational text. 
Ensure all bboxes are [x1, y1, x2, y2] and normalized to 0-1000.
CRITICAL: Only generate meaningful, non-trivial relationships. Avoid generic predicates like "near", "has", "on", "in", "of", "with".
Focus on semantic relationships that describe actual interactions between objects."""

prompt_text = """Generate a concise and meaningful scene graph for an image.

### **Requirements:**
1. **Objects:**
   - Only detect distinct objects (avoid duplicates or overlapping objects)
   - Assign unique IDs like "object_name.number" (e.g., "person.1")
   - Bounding box format: [x1, y1, x2, y2] as integers

2. **Relationships (MOST IMPORTANT):**
   - ONLY include semantic, meaningful relationships (actions, interactions)
   - AVOID generic predicates: "near", "has", "on", "in", "of", "with", "at", "by"
   - AVOID duplicate relationships
   - AVOID symmetric duplicates (if A and B are related, only include one direction)
   - Focus on action verbs: "riding", "holding", "carrying", "wearing", "looking_at", "talking_to", etc.

### **Output Format:**
```json
{
  "objects": [
    {"id": "object_name.number", "bbox": [x1, y1, x2, y2]}
  ],
  "relationships": [
    {"subject": "object_name.number", "predicate": "relationship_type", "object": "object_name.number"}
  ]
}
```

Now generate the scene graph for the image:"""


def run_optimized_inference():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")

    print(f"正在从路径加载模型: {MODEL_PATH} ...")

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto"
    )

    valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    all_files = [
        f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_exts)
    ]

    todo_files = []
    for f in all_files:
        json_name = os.path.splitext(f)[0] + ".json"
        if not os.path.exists(os.path.join(OUTPUT_DIR, json_name)):
            todo_files.append(f)

    print(
        f"📊 统计信息: 总计 {len(all_files)} 张图片 | 已跳过 {len(all_files)-len(todo_files)} 张 | 待处理 {len(todo_files)} 张"
    )

    pbar = tqdm(todo_files, desc="🚀 优化版 R1-SGG 推理中", unit="img")

    for img_name in pbar:
        img_path = os.path.join(INPUT_DIR, img_name)
        json_path = os.path.join(OUTPUT_DIR,
                                 os.path.splitext(img_name)[0] + ".json")

        try:
            messages = [{
                "role": "system",
                "content": f"{system_prompt}"
            }, {
                "role":
                "user",
                "content": [{
                    "type": "text",
                    "text": prompt_text
                }, {
                    "type": "image",
                    "image": img_path
                }]
            }]

            text = processor.apply_chat_template(messages,
                                                 tokenize=False,
                                                 add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(text=[text],
                               images=image_inputs,
                               padding=True,
                               return_tensors="pt").to("cuda")

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=False,
                    use_cache=True)

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            full_response = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]

            cleaned_response = re.sub(r'^```json\s*', '', full_response)
            cleaned_response = re.sub(r'\s*```$', '', cleaned_response)
            cleaned_response = cleaned_response.strip()

            try:
                parsed_json = json.loads(cleaned_response)
                final_data = parsed_json
            except json.JSONDecodeError:
                final_data = cleaned_response

            with open(json_path, 'w', encoding='utf-8') as jf:
                json.dump(final_data, jf, ensure_ascii=False, indent=2)

            pbar.set_postfix({"file": img_name[:15]})

        except Exception as e:
            print(f"\n❌ 处理 {img_name} 失败: {str(e)}")
            continue

    print(f"\n✅ 任务处理完成！所有 JSON 文件已存入: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_optimized_inference()

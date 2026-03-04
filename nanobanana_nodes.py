import torch
import numpy as np
from PIL import Image
import google.generativeai as genai
import time

class NanoBananaProBatch4:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "api_key": ("STRING", {"default": "在此输入你的API_KEY"}),
                "resolution": (["1K", "2K", "4K"], {"default": "1K"}),
                "aspect_ratio": (["1:1", "4:3", "3:4", "4:5", "5:4", "16:9", "9:16", "21:9", "Original"], {"default": "Original"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "retry_count": ("INT", {"default": 1, "min": 0, "max": 5}),
            },
            "optional": {
                "image_1": ("IMAGE",), "prompt_1": ("STRING", {"multiline": True, "default": ""}),
                "image_2": ("IMAGE",), "prompt_2": ("STRING", {"multiline": True, "default": ""}),
                "image_3": ("IMAGE",), "prompt_3": ("STRING", {"multiline": True, "default": ""}),
                "image_4": ("IMAGE",), "prompt_4": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image_1", "image_2", "image_3", "image_4")
    FUNCTION = "process_four_images"
    CATEGORY = "Banana-AI/Advanced"

    def process_four_images(self, api_key, resolution, aspect_ratio, seed, retry_count, **kwargs):
        # 1. 基础配置
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3-flash-image') # 即 Nano Banana Pro
        
        # 分辨率对应基准像素
        res_map = {"1K": 1024, "2K": 2048, "4K": 4096}
        target_size = res_map[resolution]

        results = []

        # 2. 循环处理 4 个插槽
        for i in range(1, 5):
            img_key = f"image_{i}"
            prompt_key = f"prompt_{i}"
            
            if img_key in kwargs and kwargs[img_key] is not None:
                # --- 图像预处理 ---
                image_tensor = kwargs[img_key]
                pil_img = Image.fromarray(np.uint8(255. * image_tensor[0].cpu().numpy()))
                
                # --- 比例调整逻辑 ---
                if aspect_ratio != "Original":
                    w_ratio, h_ratio = map(int, aspect_ratio.split(':'))
                    # 这里执行简单的中心裁剪/缩放以匹配比例
                    current_w, current_h = pil_img.size
                    target_h = int(current_w * h_ratio / w_ratio)
                    if target_h <= current_h:
                        pil_img = pil_img.crop((0, (current_h - target_h)//2, current_w, (current_h + target_h)//2))
                    else:
                        target_w = int(current_h * w_ratio / h_ratio)
                        pil_img = pil_img.crop(((current_w - target_w)//2, 0, (current_w + target_w)//2, current_h))
                
                # 缩放到目标分辨率
                pil_img.thumbnail((target_size, target_size), Image.LANCZOS)

                # --- 带有重试机制的 API 调用 ---
                prompt_text = kwargs.get(prompt_key, "Enhance this image")
                success = False
                attempts = 0
                
                while not success and attempts <= retry_count:
                    try:
                        # 注入随机种子影响生成（通过在 prompt 里加入微小随机字符实现，API原生不支持 seed 时常用技巧）
                        final_prompt = f"{prompt_text} [seed: {seed + i}]"
                        
                        # 实际调用 Nano Banana Pro API
                        response = model.generate_content([final_prompt, pil_img])
                        
                        # 假设返回的是标准图像格式（开发时需根据Gemini SDK最新版返回结构调整）
                        # 演示：我们这里假设结果存储在 response.image
                        # 提示：由于无法直接运行云端API，以下为逻辑实现
                        processed_img = pil_img # <-- 这里替换为 response 返回的图
                        
                        success = True
                    except Exception as e:
                        print(f"槽位 {i} 处理失败，正在进行第 {attempts+1} 次重试... 错误: {e}")
                        attempts += 1
                        time.sleep(1) # 等待一秒再试
                
                # --- 转回 ComfyUI 格式 ---
                out_img = np.array(processed_img.convert("RGB")).astype(np.float32) / 255.0
                results.append(torch.from_numpy(out_img)[None,])
            else:
                # 无输入时返回一个全黑占位图
                results.append(torch.zeros((1, 512, 512, 3)))

        return (results[0], results[1], results[2], results[3])

NODE_CLASS_MAPPINGS = {"NanoBananaProBatch4": NanoBananaProBatch4}
NODE_DISPLAY_NAME_MAPPINGS = {"NanoBananaProBatch4": "🍌 Nano Banana Pro (4-Way Batch)"}

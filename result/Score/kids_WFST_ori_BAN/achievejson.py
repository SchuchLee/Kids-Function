import os
import json
import re
import ast
from typing import List, Dict

def parse_txt_file(file_path: str) -> Dict:
    """解析单个txt文件并返回字典格式的数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    # 提取文件名作为name（去掉.txt扩展名）
    file_name = os.path.basename(file_path).replace('.txt', '')
    
    # 使用正则表达式解析ref_text
    ref_match = re.search(r"ref_text:\s*(\[.*?\])", content, re.DOTALL)
    if ref_match:
        ref_text_str = ref_match.group(1)
        # 使用ast.literal_eval代替eval，更安全
        try:
            ref_text = ast.literal_eval(ref_text_str)
        except (ValueError, SyntaxError):
            print(f"警告: 无法解析ref_text在文件 {file_name}")
            ref_text = []
    else:
        ref_text = []
    
    # 使用正则表达式解析Transcription
    trans_match = re.search(r"Transcription:\s*(\[.*?\])", content, re.DOTALL)
    if trans_match:
        trans_text_str = trans_match.group(1)
        # 使用ast.literal_eval代替eval，更安全
        try:
            transcription = ast.literal_eval(trans_text_str)
        except (ValueError, SyntaxError):
            print(f"警告: 无法解析Transcription在文件 {file_name}")
            transcription = []
    else:
        transcription = []
    
    # 提取duration
    duration_match = re.search(r"Audio duration:\s*([\d.]+)\s*seconds", content)
    duration = float(duration_match.group(1)) if duration_match else 0.0
    
    # 提取word count
    word_count_match = re.search(r"Word count in reference text:\s*(\d+)", content)
    word_count = int(word_count_match.group(1)) if word_count_match else 0
    
    return {
        "name": file_name,
        "ref_text": ref_text,
        "transcription": transcription,
        "duration": duration,
        "word_count": word_count
    }

def convert_txt_to_json(input_dir: str, output_dir: str = None):
    """将指定目录下的所有txt文件转换为JSON格式"""
    if output_dir is None:
        output_dir = input_dir
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有txt文件
    txt_files = [f for f in os.listdir(input_dir) if f.endswith('.txt')]
    
    if not txt_files:
        print("未找到任何txt文件")
        return
    
    print(f"找到 {len(txt_files)} 个txt文件")
    
    # 存储所有转换后的数据
    all_data = []
    
    for txt_file in txt_files:
        txt_path = os.path.join(input_dir, txt_file)
        print(f"正在处理: {txt_file}")
        
        try:
            # 解析txt文件
            data = parse_txt_file(txt_path)
            all_data.append(data)
            
            # 为每个文件单独保存JSON
            json_filename = txt_file.replace('.txt', '.json')
            json_path = os.path.join(output_dir, json_filename)
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            print(f"已保存: {json_filename}")
            
        except Exception as e:
            print(f"处理文件 {txt_file} 时出错: {str(e)}")
    
    # 保存合并的JSON文件
    combined_json_path = os.path.join(output_dir, 'all_converted_data.json')
    with open(combined_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n转换完成！")
    print(f"单独文件保存在: {output_dir}")
    print(f"合并文件保存为: all_converted_data.json")
    print(f"总共处理了 {len(all_data)} 个文件")

def main():
    """主函数"""
    # 设置输入和输出目录
    input_directory = "/home/lishuhe/DysfluentWFST/result/Score/kids_WFST_ori_BAN"
    output_directory = "/home/lishuhe/DysfluentWFST/result/Score/kids_WFST_ori_BAN"
    
    print("开始转换txt文件到JSON格式...")
    print(f"输入目录: {input_directory}")
    print(f"输出目录: {output_directory}")
    print("-" * 50)
    
    convert_txt_to_json(input_directory, output_directory)

if __name__ == "__main__":
    main()

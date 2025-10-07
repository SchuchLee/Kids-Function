import ast
import os
import glob

def calculate_phoneme_error_rate(ref_phonemes, hyp_phonemes):
    """
    计算两个音素列表之间的音素错误率 (PER)。

    参数:
    ref_phonemes (list): 参考音素列表。
    hyp_phonemes (list): 假设音素列表。

    返回:
    tuple: (per_value, substitutions, deletions, insertions, num_ref_phonemes)
           如果参考列表为空且假设列表也为空，则 PER 为 0。
           如果参考列表为空但假设列表不为空，则 PER 为 float('inf')。
    """
    n_ref = len(ref_phonemes)
    n_hyp = len(hyp_phonemes)

    # 处理参考列表为空的边界情况
    if n_ref == 0:
        if n_hyp == 0:
            return 0.0, 0, 0, 0, 0  # PER, S, D, I, N_ref
        else:
            # 所有假设音素都是插入错误，N_ref 为 0
            # PER = (0 + 0 + n_hyp) / 0，通常定义为无穷大或100%错误
            return float('inf'), 0, 0, n_hyp, 0 # PER, S, D, I, N_ref

    # 初始化DP表 (Levenshtein 距离)
    # dp[i][j] 将存储 ref_phonemes[:i] 和 hyp_phonemes[:j] 之间的编辑距离
    dp = [[0] * (n_hyp + 1) for _ in range(n_ref + 1)]

    # DP表的基准情况
    # 将 ref 的 i 个字符删除以得到空字符串的成本
    for i in range(n_ref + 1):
        dp[i][0] = i
    # 将 j 个字符插入到空 ref 中以得到 hyp_phonemes[:j] 的成本
    for j in range(n_hyp + 1):
        dp[0][j] = j

    # 填充DP表
    for i in range(1, n_ref + 1):
        for j in range(1, n_hyp + 1):
            cost = 0 if ref_phonemes[i-1] == hyp_phonemes[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1,          # 从 ref 中删除
                           dp[i][j-1] + 1,          # 向 ref 中插入
                           dp[i-1][j-1] + cost)     # 替换或匹配

    # 回溯以计算 S, D, I
    substitutions = 0
    deletions = 0
    insertions = 0
    
    r, c = n_ref, n_hyp  # 从DP表的右下角开始
    while r > 0 or c > 0:
        # 如果参考字符串已耗尽，则剩余的假设字符串中的音素都是插入
        if r == 0:
            insertions += c
            c = 0 # 或者直接 break
            continue # 用 continue 以防万一 c 也为0时逻辑清晰
        
        # 如果假设字符串已耗尽，则剩余的参考字符串中的音素都是删除
        if c == 0:
            deletions += r
            r = 0 # 或者直接 break
            continue

        # 计算如果进行替换操作的成本 (如果音素相同则为0，不同则为1)
        cost_if_sub = 1 if ref_phonemes[r-1] != hyp_phonemes[c-1] else 0

        # 优先顺序：匹配/替换 -> 删除 -> 插入 (这是常见的处理方式)
        if dp[r][c] == dp[r-1][c-1] + cost_if_sub: # 匹配或替换
            if cost_if_sub == 1:
                substitutions += 1
            r -= 1
            c -= 1
        elif dp[r][c] == dp[r-1][c] + 1: # 从参考中删除
            deletions += 1
            r -= 1
        elif dp[r][c] == dp[r][c-1] + 1: # 向参考中插入
            insertions += 1
            c -= 1
        else:
            # 在正确填充的DP表中，此情况不应发生
            # Levenshtein 距离的 S, D, I 成本均为 1
            raise Exception("PER回溯逻辑中出现错误。")

    # 计算 PER
    # 此时 n_ref > 0
    if n_ref > 0:
        per_value = (substitutions + deletions + insertions) / n_ref
    else: # 这个分支理论上不会走到，因为 n_ref=0 的情况已在函数开头处理
        per_value = float('inf') if (substitutions + deletions + insertions) > 0 else 0.0

    return per_value, substitutions, deletions, insertions, n_ref

def read_reference_phonemes(file_path):
    """读取参考文件中的phoneme列表"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            # 尝试修复常见的语法错误
            content = content.replace("'AY, 'R'", "'AY', 'R'")  # 修复缺少的单引号
            return ast.literal_eval(content)
    except Exception as e:
        print(f"错误: 读取参考文件 {file_path} 失败。错误信息: {e}")
        return None

def read_hypothesis_phonemes(file_path):
    """读取假设文件中的transcription phoneme列表"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith('Transcription:'):
                    # 提取Transcription:后面的列表
                    phoneme_str = line.split('Transcription:')[1].strip()
                    return ast.literal_eval(phoneme_str)
            
            # 如果没有找到Transcription行，检查是否文件只包含一个列表（类似参考文件格式）
            if len(lines) <= 2:  # 简单的列表文件
                content = ''.join(lines).strip()
                try:
                    return ast.literal_eval(content)
                except:
                    pass
        
        print(f"警告: 在文件 {file_path} 中未找到 'Transcription:' 行且无法解析为简单列表")
        return None
    except Exception as e:
        print(f"错误: 读取假设文件 {file_path} 失败。错误信息: {e}")
        return None

def main():
    # 目录路径
    ref_dir = "/home/lishuhe/DysfluentWFST/result/multitudes/all/handscript"
    hyp_dir = "/home/lishuhe/DysfluentWFST/result/multitudes/all/kids_WFST_sub"
    output_dir = "/home/lishuhe/DysfluentWFST/result/multitudes/all"
    
    # 生成输出文件名（包含时间戳）
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"PER_Material_Results_{timestamp}.txt")
    
    # 检查目录是否存在
    if not os.path.exists(ref_dir):
        print(f"错误: 参考目录不存在: {ref_dir}")
        return
    if not os.path.exists(hyp_dir):
        print(f"错误: 假设目录不存在: {hyp_dir}")
        return
    
    # 获取参考目录中的所有txt文件
    ref_files = glob.glob(os.path.join(ref_dir, "*.txt"))
    
    if not ref_files:
        print(f"错误: 参考目录中没有找到txt文件: {ref_dir}")
        return
    
    # 存储结果
    results = []
    total_per = 0
    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0
    total_ref_phonemes = 0
    processed_files = 0
    
    # 按阅读材料分组存储结果
    material_stats = {}
    
    # 创建输出内容列表
    output_lines = []
    
    def add_output(text):
        """同时打印到控制台和添加到输出列表"""
        print(text)
        output_lines.append(text)
    
    add_output("=" * 80)
    add_output("音素错误率 (PER) 计算结果")
    add_output("=" * 80)
    add_output("")
    
    # 处理每个参考文件
    for ref_file in ref_files:
        filename = os.path.basename(ref_file)
        hyp_file = os.path.join(hyp_dir, filename)
        
        # 提取阅读材料名称（去掉最后的_XXX.txt部分）
        material_name = '_'.join(filename.replace('.txt', '').split('_')[:-1])
        
        # 检查对应的假设文件是否存在
        if not os.path.exists(hyp_file):
            add_output(f"警告: 假设文件不存在，跳过: {filename}")
            continue
        
        # 读取phoneme列表
        ref_phonemes = read_reference_phonemes(ref_file)
        hyp_phonemes = read_hypothesis_phonemes(hyp_file)
        
        if ref_phonemes is None or hyp_phonemes is None:
            add_output(f"警告: 跳过文件 {filename}，无法读取phoneme列表")
            continue
        
        # 计算PER
        per, s, d, i, n_ref = calculate_phoneme_error_rate(ref_phonemes, hyp_phonemes)
        
        # 计算各类错误的PER
        sub_per = s / n_ref if n_ref > 0 else 0
        del_per = d / n_ref if n_ref > 0 else 0
        ins_per = i / n_ref if n_ref > 0 else 0
        
        # 存储结果
        result = {
            'filename': filename,
            'material': material_name,
            'per': per,
            'substitutions': s,
            'deletions': d,
            'insertions': i,
            'n_ref': n_ref,
            'sub_per': sub_per,
            'del_per': del_per,
            'ins_per': ins_per
        }
        results.append(result)
        
        # 初始化材料统计
        if material_name not in material_stats:
            material_stats[material_name] = {
                'files': 0,
                'total_per': 0,
                'total_substitutions': 0,
                'total_deletions': 0,
                'total_insertions': 0,
                'total_ref_phonemes': 0
            }
        
        # 累计统计
        if per != float('inf'):
            total_per += per
            total_substitutions += s
            total_deletions += d
            total_insertions += i
            total_ref_phonemes += n_ref
            processed_files += 1
            
            # 材料分组统计
            material_stats[material_name]['files'] += 1
            material_stats[material_name]['total_per'] += per
            material_stats[material_name]['total_substitutions'] += s
            material_stats[material_name]['total_deletions'] += d
            material_stats[material_name]['total_insertions'] += i
            material_stats[material_name]['total_ref_phonemes'] += n_ref
        
        # 打印单个文件结果
        add_output(f"文件: {filename} (材料: {material_name})")
        add_output(f"  参考音素数量: {n_ref}")
        add_output(f"  假设音素数量: {len(hyp_phonemes)}")
        if per == float('inf'):
            add_output(f"  PER: inf (参考列表为空)")
        else:
            add_output(f"  PER: {per:.4f} ({per*100:.2f}%)")
        add_output(f"  替换错误 (S): {s} (PER: {sub_per:.4f})")
        add_output(f"  删除错误 (D): {d} (PER: {del_per:.4f})")
        add_output(f"  插入错误 (I): {i} (PER: {ins_per:.4f})")
        add_output("")
    
    # 打印各个阅读材料的统计结果
    add_output("=" * 80)
    add_output("按阅读材料分组的统计结果")
    add_output("=" * 80)
    add_output("")
    
    for material_name in sorted(material_stats.keys()):
        stats = material_stats[material_name]
        if stats['files'] == 0:
            continue
            
        avg_per = stats['total_per'] / stats['files']
        avg_sub_per = stats['total_substitutions'] / stats['total_ref_phonemes'] if stats['total_ref_phonemes'] > 0 else 0
        avg_del_per = stats['total_deletions'] / stats['total_ref_phonemes'] if stats['total_ref_phonemes'] > 0 else 0
        avg_ins_per = stats['total_insertions'] / stats['total_ref_phonemes'] if stats['total_ref_phonemes'] > 0 else 0
        
        add_output(f"阅读材料: {material_name}")
        add_output(f"  处理文件数: {stats['files']}")
        add_output(f"  总参考音素数: {stats['total_ref_phonemes']}")
        add_output(f"  平均 PER: {avg_per:.4f} ({avg_per*100:.2f}%)")
        add_output(f"  替换错误平均 PER: {avg_sub_per:.4f} ({avg_sub_per*100:.2f}%)")
        add_output(f"  删除错误平均 PER: {avg_del_per:.4f} ({avg_del_per*100:.2f}%)")
        add_output(f"  插入错误平均 PER: {avg_ins_per:.4f} ({avg_ins_per*100:.2f}%)")
        add_output(f"  总错误数: S={stats['total_substitutions']}, D={stats['total_deletions']}, I={stats['total_insertions']}")
        add_output("")
    
    # 打印总体统计
    add_output("=" * 80)
    add_output("总体统计结果")
    add_output("=" * 80)
    add_output("")
    
    if processed_files == 0:
        add_output("错误: 没有成功处理任何文件")
        return
    
    # 计算平均PER
    avg_per = total_per / processed_files
    avg_sub_per = total_substitutions / total_ref_phonemes if total_ref_phonemes > 0 else 0
    avg_del_per = total_deletions / total_ref_phonemes if total_ref_phonemes > 0 else 0
    avg_ins_per = total_insertions / total_ref_phonemes if total_ref_phonemes > 0 else 0
    
    add_output(f"处理的文件数量: {processed_files}")
    add_output(f"总参考音素数量: {total_ref_phonemes}")
    add_output(f"阅读材料数量: {len(material_stats)}")
    add_output("")
    add_output(f"1. 总平均 PER: {avg_per:.4f} ({avg_per*100:.2f}%)")
    add_output("")
    add_output(f"2. 各类错误的总平均 PER:")
    add_output(f"   替换错误平均 PER: {avg_sub_per:.4f} ({avg_sub_per*100:.2f}%)")
    add_output(f"   删除错误平均 PER: {avg_del_per:.4f} ({avg_del_per*100:.2f}%)")
    add_output(f"   插入错误平均 PER: {avg_ins_per:.4f} ({avg_ins_per*100:.2f}%)")
    add_output("")
    add_output(f"总错误数量统计:")
    add_output(f"   总替换错误: {total_substitutions}")
    add_output(f"   总删除错误: {total_deletions}")
    add_output(f"   总插入错误: {total_insertions}")
    add_output(f"   总错误: {total_substitutions + total_deletions + total_insertions}")
    
    # 保存结果到文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for line in output_lines:
                f.write(line + '\n')
        add_output("")
        add_output("=" * 80)
        add_output(f"结果已保存到文件: {output_file}")
        add_output("=" * 80)
    except Exception as e:
        print(f"错误: 无法保存结果到文件 {output_file}。错误信息: {e}")

if __name__ == "__main__":
    main()
Welcome to the cfda_spider wiki!
import argparse
import copy
import json
import os
import re
import time
from collections import Counter
from functools import reduce

# import jieba

__all__ = ["stat_sentence", "dic2items", "seg_sentence", "stopwordslist", "show_correlation_matrix",
           "chinese_to_arabic", "calc_time", "seg2sens", "sort_dict", "dirlist"]


def plot_attention(query1, query2, d):
    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.ticker as ticker

    assert isinstance(query1, list)
    assert isinstance(query2, list)
    d = d.transpose()
    col = [t for t in query2]  # 需要显示的词
    index = [t for t in query1]  # 需要显示的词
    df = pd.DataFrame(d, columns=col, index=index)

    fig = plt.figure()

    ax = fig.add_subplot(111)

    cax = ax.matshow(df, interpolation='nearest', cmap='hot_r')
    fig.colorbar(cax)

    tick_spacing = 1
    ax.xaxis.set_major_locator(ticker.MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(tick_spacing))

    # fontdict = {'rotation': 'vertical'}    #设置文字旋转
    fontdict = {'rotation': 90}  # 或者这样设置文字旋转
    # ax.set_xticklabels([''] + list(df.columns), rotation=90)  #或者直接设置到这里
    # Axes.set_xticklabels(labels, fontdict=None, minor=False, **kwargs)
    ax.set_xticklabels([''] + list(df.columns), fontdict=fontdict)
    ax.set_yticklabels([''] + list(df.index))

    plt.show()


def plot_embedding(embeddings, tag_list, keep_idx=None, texts=None):
    """
    :param embeddings: 节点的embedding表示 n*m
    :param tag_list: 节点类型 n*1
    :param texts: 节点描述字符串 n*1 不需要添加的字符串的节点id用None表示
    :return:
    """

    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    model = TSNE(n_components=2)
    node_pos = model.fit_transform(embeddings)
    if texts is not None:
        for id in range(len(texts)):
            text = texts[id]
            if text is None:
                continue
            x = node_pos[id][0]
            y = node_pos[id][1]
            plt.text(x, y, text, fontsize="xx-small", fontproperties='SimHei')

    color_idx = {}
    for i in range(len(tag_list)):
        color_idx.setdefault(tag_list[i], [])
        color_idx[tag_list[i]].append(i)

    for c, idx in color_idx.items():
        n_idx = []
        if keep_idx is not None:
            for id in idx:
                if id in keep_idx:
                    n_idx.append(id)
        else:
            n_idx = idx
        plt.scatter(node_pos[n_idx, 0], node_pos[n_idx, 1], label=c)
    plt.legend()
    plt.show()


def is_over(index1, index2):
    '''
    判断两个句子的交叠情况
    :param index1:
    :param index2:
    :return:
    '''
    assert len(index1) == 2 and len(index2) == 2
    if index1[0] >= index2[1]:
        return 0

    if index2[0] >= index1[1]:
        return 0

    if index1[0] == index2[0] and index1[1] == index2[1]:
        return 5

    if index1[0] >= index2[0] and index1[1] <= index2[1]:
        return 1

    if index2[0] >= index1[0] and index2[1] <= index1[1]:
        return 2

    if index1[0] <= index2[0] and index1[1] >= index2[0]:
        return 3

    if index2[0] <= index1[0] and index2[1] >= index1[0]:
        return 4


def read_txt(file_path, encoding):
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        text = f.read()
        # text = text.split("\n")
    return text


def read_txt_lines(file_path):
    content = read_txt(file_path)
    lines = content.split("\n")
    for line_id in range(len(lines)):
        lines[line_id] = lines[line_id].strip()
    return lines


def read_json(file_path):
    with open(file_path, 'r', encoding='utf8') as f:
        json_object = json.load(f)
    return json_object


def save_json(file_path, json_object):
    with open(file_path, 'w', encoding='utf8') as f:
        json.dump(json_object, f, ensure_ascii=False, indent=2)


def save_txt(file_path, lines):
    if isinstance(lines, list):
        lines = "\n".join(lines)
    elif isinstance(lines, set):
        lines = "\n".join(lines)
    else:
        lines = str(lines)
    with open(file_path, 'w', encoding='utf8') as f:
        f.writelines(lines)


def stopwordslist(filepath):
    stopwords = [line.strip() for line in open(filepath, 'r', encoding='utf-8').readlines()]
    return stopwords


def remove_punctuation(line):
    punctuation = """!"#$%&'()*+,-./:;<=>?@\\[^]_`{|}~！？｡＂＃＄％＆＇（）＊＋－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘'‛“”„‟…‧﹏"""
    new_line = ""
    for c in line:
        if c in punctuation:
            new_line += " "
        else:
            new_line += c
    return new_line


# 对句子进行分词
def seg_sentence(sentence, stopwords):
    sentence_seged = jieba.cut(sentence.strip())
    # stopwords = stopwordslist('./stopwords.txt')  # 这里加载停用词的路径
    outstr = []
    for word in sentence_seged:
        if word not in stopwords:
            if word != '\t':
                outstr.append(word)
    # if sentence.
    return outstr


def match_punctuation(start_index, index_offset, sen_indexs, his_text):
    punc_stack = []
    punc_mapper = {
        "(": ")",
        "[": "]",
        "【": "】",
        "{": "}",
        "（": "）",
        "“": "”",
    }
    rever_punc_mapper = dict(zip(punc_mapper.values(), punc_mapper.keys()))
    sen_index = sen_indexs[start_index]
    in_text = his_text[sen_index[0]:sen_index[1]]

    # for char in in_text:
    #     if char in punc_mapper.keys():
    #         punc_stack.append(char)
    #         break
    end_index = start_index

    last_index = start_index + index_offset if start_index + index_offset < len(sen_indexs) else len(
        sen_indexs)
    for index in range(start_index, last_index):
        sen_index = sen_indexs[index]
        in_text = his_text[sen_index[0]:sen_index[1]]
        for char in in_text:
            if char in punc_mapper.values():
                if len(punc_stack) == 0:
                    break
                top_char = punc_stack.pop(-1)
                if top_char == rever_punc_mapper[char]:
                    continue
                else:  # 病例书写错误，直接返回
                    punc_stack = []
                    break
            elif char in punc_mapper.keys():
                punc_stack.append(char)
            elif char in ['"']:
                if len(punc_stack) != 0 and punc_stack[-1] == char:
                    punc_stack.pop(-1)
                    continue
                else:
                    punc_stack.append(char)
        if len(punc_stack) == 0:
            end_index = index
            break
    if len(punc_stack) != 0:
        end_index = start_index
    return end_index


def seg2sens(sentence: str) -> list:
    """
    将句子分割成单独的句子
    :param sentence:
    :return:
    """
    seg_pattern = "[,?!;，。？！；\n]"
    sens = re.split(seg_pattern, sentence)
    return sens


def seg2indexs(sentence: str) -> list:
    """
    将句子分割成单独的句子
    :param sentence:
    :return:
    """
    seg_pattern = "([,?!;，。？！；\n\r]+)"
    match_results = re.finditer(seg_pattern, sentence)
    index_buffer_list = []
    for match_result in match_results:
        start, end = match_result.span(1)
        index_buffer_list.append([start, end])

    sens = [0]
    for index, item in enumerate(index_buffer_list):
        sens.append(item[0])
        sens.append(item[1])
    sens.append(len(sentence))
    sens = [(sens[index], sens[index + 1]) for index in range(0, len(sens), 2)]
    # if sens[-1][0] == sens[-1][1]:
    #     sens.remove(sens[-1])
    result_sens = []
    for sen in sens:
        start, end = sen
        if sen[0] == sen[1]:
            continue

        elif "." in sentence[start:end] or ":" in sentence[start:end] or "：" in sentence[start:end]:

            char_start = start
            for char_index in range(start, end):
                char = sentence[char_index]
                if char == "." or char == ":" or char == "：":
                    char_pre = "a"
                    char_aft = "a"
                    if char_index - 1 >= 0:
                        char_pre = sentence[char_index - 1]
                    if char_index + 1 < len(sentence):
                        char_aft = sentence[char_index + 1]
                    if is_chinese(char_pre) and is_chinese(char_aft):
                        result_sens.append([char_start, char_index])
                        char_start = char_index + 1
            if char_start < end:
                result_sens.append([char_start, end])
        else:
            result_sens.append(sen)
    filter_result = []
    for sen_index in result_sens:
        sen = sentence[sen_index[0]:sen_index[1]]
        if len(sen.strip()) == 0:
            continue
        filter_result.append(sen_index)
    new_sen_indexs = []
    index = 0
    while index < len(filter_result):
        sen_index = list(filter_result[index])

        in_text = sentence[sen_index[0]:sen_index[1]]
        if re.match('.*[\'\"\(\)“”\[\]【】\{\}（）].*', in_text) is None:
            new_sen_indexs.append(sen_index)
            index += 1
        else:

            end_index = match_punctuation(index, 4, filter_result, sentence)
            sen_index[1] = filter_result[end_index][1]
            index = end_index + 1
            new_sen_indexs.append(sen_index)
    sen_indexs = new_sen_indexs

    if len(sen_indexs) > 0:
        sen_indexs.reverse()
        new_sen_indexs = [sen_indexs.pop()]

        while len(sen_indexs) > 0:
            sen_index_last = new_sen_indexs[-1]
            sen_index = sen_indexs.pop()
            sub_sen = sentence[sen_index_last[1]:sen_index[0] + 1]
            if sub_sen.strip() in [",:", "，：", ",：", "，:"]:
                sen_index_last[1] = sen_index[1]
            else:
                new_sen_indexs.append(sen_index)
        return new_sen_indexs

    return sen_indexs


def is_chinese(char):
    pattern_num_comma = r"[\u4E00-\u9FA5]"
    return re.match(pattern_num_comma, char)


def stat_sentence(str_list):
    data = dict(Counter(str_list))
    return data


def dic2items(dic):
    '''
    python字典格式转换为元祖对
    :param dic:
    :return:
    '''
    keys = dic.keys()
    values = dic.values()
    lst = [(key, val) for key, val in zip(keys, values)]
    return lst


def show_correlation_matrix(keys, matrix):
    keys = list(keys)
    w, h = matrix.shape
    assert w == h
    assert w == len(keys)
    str_row_elem = ["{0:5}".format(key) for key in keys]
    str_row = reduce(lambda x, y: x + y, str_row_elem)
    print(" " * 5 + str_row)
    for i in range(h):
        str_row_elem = ["{0:4.4} ".format(num) for num in matrix[i, :]]
        str_row = reduce(lambda x, y: x + y, str_row_elem)
        str_row = "{0:5}".format(keys[i]) + ": " + str_row
        print(str_row)


common_used_numerals_tmp = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
                            '十': 10, '百': 100, '千': 1000, '万': 10000, '亿': 100000000}
common_used_numerals = {}
for key in common_used_numerals_tmp:
    common_used_numerals[key] = common_used_numerals_tmp[key]


def chinese2digits(uchars_chinese):
    total = 0
    r = 1  # 表示单位：个十百千...
    for i in range(len(uchars_chinese) - 1, -1, -1):
        val = common_used_numerals.get(uchars_chinese[i])
        if val >= 10 and i == 0:  # 应对 十三 十四 十*之类
            if val > r:
                r = val
                total = total + val
            else:
                r = r * val
                # total =total + r * x
        elif val >= 10:
            if val > r:
                r = val
            else:
                r = r * val
        else:
            total = total + r * val
    return total


num_str_start_symbol = ['一', '二', '两', '三', '四', '五', '六', '七', '八', '九',
                        '十']
more_num_str_symbol = ['零', '一', '二', '两', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万', '亿']


def chinese_to_arabic(oriStr):
    lenStr = len(oriStr);
    aProStr = ''
    if lenStr == 0:
        return aProStr;

    hasNumStart = False;
    numberStr = ''
    for idx in range(lenStr):
        if oriStr[idx] in num_str_start_symbol:
            if not hasNumStart:
                hasNumStart = True;

            numberStr += oriStr[idx]
        else:
            if hasNumStart:
                if oriStr[idx] in more_num_str_symbol:
                    numberStr += oriStr[idx]
                    continue
                else:
                    numResult = str(chinese2digits(numberStr))
                    numberStr = ''
                    hasNumStart = False;
                    aProStr += numResult

            aProStr += oriStr[idx]
            pass

    if len(numberStr) > 0:
        resultNum = chinese2digits(numberStr)
        aProStr += str(resultNum)

    return aProStr


def doc_2_sens(text, max_len, is_overlap=False):
    text = "".join(text)
    sen_indexs = seg2indexs(text)
    result_sens = []
    sen = []
    for index, sen_index in enumerate(sen_indexs):
        sen_index = list(sen_index)

        if index == len(sen_indexs) - 1:
            sen_index[1] = len(text)
        else:
            sen_index[1] = sen_indexs[index + 1][0]

        cur_sen_len = sen_index[1] - sen_index[0]
        if len(sen) > 0:
            sen_len = sen[1] - sen[0]
            if sen_len + cur_sen_len > max_len:  # 如果句子过长，那么把之前的句子先加进段落中
                result_sens.append(sen)
                sen = sen_index
            else:  # 否则更新句子长度
                sen[1] = sen_index[1]

            # 如果句子进入结尾，那么把句子加入到段落中
            if text[sen[1] - 1] in ".。？！?!":
                sen[1] = sen_index[1]
                result_sens.append(sen)
                sen = []
        else:
            sen = sen_index
    if len(sen) != 0:
        result_sens.append(sen)

    if is_overlap:
        new_result_sens = []
        for result_sen in result_sens:
            start, end = result_sen
            if end - start > max_len:
                cur_start = start
                cur_end = cur_start + max_len
                new_result_sens.append([cur_start, cur_end])
                while True:
                    cur_start = cur_end - 20
                    cur_end = cur_start + max_len
                    if cur_end > end:
                        cur_end = end
                        new_result_sens.append([cur_start, cur_end])
                        break
                    else:
                        new_result_sens.append([cur_start, cur_end])
            else:
                new_result_sens.append(result_sen)

        return new_result_sens
    return result_sens


def dirlist(path, allfile, suffix=None, prefix=None):
    filelist = os.listdir(path)
    for filename in filelist:
        filepath = os.path.join(path, filename)
        if os.path.isdir(filepath):
            dirlist(filepath, allfile, suffix, prefix)
        else:
            suffix_fit = True
            prefix_fit = True
            filename = os.path.split(filepath)[-1]
            if suffix is not None:
                if not filename.endswith(suffix):
                    suffix_fit = False
            if prefix is not None:
                if not filename.startswith(prefix):
                    prefix_fit = False
            if suffix_fit and prefix_fit:
                allfile.append(filepath)


def calc_time(fun):
    def _calc_time(*args, **kwargs):
        start = time.time()
        ret = fun(*args, **kwargs)
        print("%s calc time:%s" % (getattr(fun, "__name__"), time.time() - start))
        # l = list(args)
        # print("args: %s" % args)
        return ret

    return _calc_time


def get_args():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument(
        '-c', '--config',
        metavar='C',
        default='None',
        help='The Configuration file')

    argparser.add_argument(
        '-i', '--in_dir',
        metavar='I',
        default='None',
        help='input dir path')

    argparser.add_argument(
        '-o', '--out_dir',
        metavar='O',
        default='None',
        help='out dir path')

    args = argparser.parse_args()
    return args


def create_dirs(dirs):
    """
    dirs - a list of directories to create if these directories are not found
    :param dirs:
    :return exit_code: 0:success -1:failed
    """
    try:
        for dir_ in dirs:
            if not os.path.exists(dir_):
                os.makedirs(dir_)
        return 0
    except Exception as err:
        print("Creating directories error: {0}".format(err))
        exit(-1)


def word_list_n_gram(words, n_gram=1):
    assert n_gram >= 1
    results = []
    for word_index in range(len(words)):
        # results.append(words[word_index])
        for offset in range(n_gram):
            if offset + word_index < len(words):
                sen = "".join(list(words[word_index: word_index + offset + 1]))
                results.append(sen)
    return results


def PowerSetsRecursive(items):
    """Use recursive call to return all subsets of items, include empty set"""

    if len(items) == 0:
        # if the lsit is empty, return the empty list
        return [[]]

    subsets = []
    first_elt = items[0]  # first element
    rest_list = items[1:]

    # Strategy:Get all subsets of rest_list; for each of those subsets, a full subset list
    # will contain both the original subset as well as a version of the sebset that contains the first_elt

    for partial_sebset in PowerSetsRecursive(rest_list):
        subsets.append(partial_sebset)
        next_subset = partial_sebset[:] + [first_elt]
        subsets.append(next_subset)
    return subsets


def PowerSetsRecursive2(items):
    # the power set of the empty set has one element, the empty set
    result = [[]]
    for x in items:
        result.extend([subset + [x] for subset in result])
    result = sorted(result, key=lambda k: len(k), reverse=True)
    return result


def PowerSetsRecursive_limit(items, max_elem):
    from copy import deepcopy
    result_set = [set()]

    items = list(range(len(items)))
    for _ in range(max_elem):
        new_result_set = []
        for sub_set in result_set:
            for item in items:
                sub_set = deepcopy(sub_set)
                if item not in sub_set:
                    sub_set.add(item)
                    new_result_set.append(sub_set)
        result_set.extend(new_result_set)
    return result_set


def sort_dict(input_dict):
    input_dict = copy.deepcopy(input_dict)
    input_dict = zip(input_dict.keys(), input_dict.values())
    input_dict = sorted(input_dict, key=lambda x: x[1], reverse=True)
    return input_dict


def parse_data(line):
    """
    在标注文件中，标签直接包含在标注的病例文本中间，需要将标签，标签内容，原始病例分别单独保存
    :param filename:
    :return:
    """
    g_dict = {}
    content = line
    out_list = re.findall(r"#_#(.*?)//(.*?)#_#", content)
    rep_list = re.findall(r"(#_#(.*?)//(.*?)#_#)", content)
    for (name, tag) in out_list:
        if tag not in g_dict:
            g_dict[tag] = {}
        if name not in g_dict[tag]:
            g_dict[tag][name] = 0
        g_dict[tag][name] += 1
    for patt, repl, _ in rep_list:
        content = content.replace(patt, repl)
    return g_dict


def del_not_chinese(sen):
    pattern_num_comma = r"[^\u4E00-\u9FA5]+"
    return re.sub(pattern_num_comma, "", sen)


def md5(s: str):
    from hashlib import md5 as ori_md5
    return ori_md5(s.encode("utf8")).hexdigest()


def copy_file(src_file, dst_file):
    """此函数的功以实现复制文件
    src_file : 源文件名
    dst_file : 目标文件名
    """
    try:
        fr = open(src_file, "rb")  # fr读文件
        try:
            try:
                fw = open(dst_file, 'wb')  # fw写文件
                try:
                    while True:
                        data = fr.read(4096)
                        if not data:
                            break
                        fw.write(data)
                except:
                    print("可能U盘被拔出...")
                finally:
                    fw.close()  # 关闭写文件
            except OSError:
                print("打开写文件失败")
                return False
        finally:
            fr.close()  # 关闭读文件
    except OSError:
        print("打开读文件失败")
        return False
    return True


def find_kernal(word, all_word):
    cur_buwei = ""  # 寻找症状中最大匹配长度的部位，去除部位后，剩余部分作为症状存储
    for buwei in all_word:
        if buwei in word and len(buwei) > len(cur_buwei):
            cur_buwei = buwei
    return cur_buwei


def find_kernal_all(word, all_word):
    ori_word = word

    match_buweis = []

    for buwei in all_word:
        if buwei in word:
            match_buweis.append((word.index(buwei), word.index(buwei) + len(buwei)))
    match_buweis = sorted(match_buweis, key=lambda x: x[1] - x[0], reverse=True)

    res_match_buweis = []
    for match_buwei in match_buweis:
        is_used = False
        for used_match_buwei in res_match_buweis:
            used_start = used_match_buwei[0]
            used_end = used_match_buwei[1]

            match_start = match_buwei[0]
            match_end = match_buwei[1]

            if used_start >= match_buwei[0] and used_start < match_buwei[1]:
                is_used = True
                break
            if used_end > match_buwei[0] and used_end <= match_buwei[1]:
                is_used = True
                break

            if match_buwei[0] >= used_start and match_buwei[1] <= used_end:
                is_used = True
                break

        if not is_used:
            res_match_buweis.append(match_buwei)
    # res_match_buweis = [word[match_buwei[0]:match_buwei[1]] for match_buwei in res_match_buweis]
    res_match_buweis = [[match_buwei[0], match_buwei[1]] for match_buwei in res_match_buweis]

    return res_match_buweis


def find_kernals(word, all_word):
    cur_kernal = []  # 寻找症状中最大匹配长度的部位，去除部位后，剩余部分作为症状存储
    cur_kernal_index = []
    cur_length = 0

    for kernal in all_word:
        common_char_count, match_char_index_kernal, match_char_index_word = orderd_sim(kernal, word)
        # if buwei in word and len(buwei) > cur_length:
        if common_char_count != len(kernal):
            continue

        if common_char_count > cur_length:
            cur_length = common_char_count
            cur_kernal = [kernal]
            cur_kernal_index = [match_char_index_word]
        elif common_char_count == cur_length:
            cur_kernal.append(kernal)
            cur_kernal_index.append(match_char_index_word)

    return cur_kernal, cur_kernal_index


def remove_xingzhi(kernal, xingzhi):
    ori_kernal = kernal
    if '性' in kernal:
        for xingzhi_item in xingzhi:
            if xingzhi_item in kernal:
                kernal = kernal.split(xingzhi_item)[-1]
                if len(kernal) != 0:
                    return kernal
        else:
            return kernal
    else:
        return kernal


# import pyhanlp


def word_weight(kernal):
    weights = []
    chars = []
    if len(kernal) < 2:
        for char in kernal:
            chars.append(char)
            weights.append(1.0)
    else:
        terms = pyhanlp.HanLP.segment(kernal)
        for term in terms:
            tags = str(term).split('/')
            tag = tags[-1]
            if 'n' in tag:
                weight = 1.0
            elif 'v' in tag:
                weight = 1.0
            elif 'c' in tag:
                weight = 0.5
            elif tag == 'f':
                weight = 0.5
            else:
                weight = 0.5

            word = term.word
            for char in word:
                weights.append(weight)
                chars.append(char)
    # norm
    # weights_sum = sum(weights)
    # weights = [weight / weights_sum for weight in weights]

    return weights


def orderd_sim(a, b):
    '''
    计算两个字符串的最长匹配字符串，并返回匹配字数，具体匹配字的序号
    :param a:
    :param b:
    :return:
    '''
    lena = len(a)
    lenb = len(b)
    c = [[0 for i in range(lenb + 1)] for j in range(lena + 1)]

    pp = []
    for i in range(lena + 1):
        p = []
        for j in range(lenb + 1):
            p.append(["", ""])
        pp.append(p)
    pp[0][0][0] = '#'
    pp[0][0][1] = '#'

    for i in range(1, lena + 1):
        pp[i][0][0] = a[0:i]
        pp[i][0][1] = '#' * len(a[0:i])

    for i in range(1, lenb + 1):
        pp[0][i][0] = '#' * len(b[0:i])
        pp[0][i][1] = b[0:i]

    for i in range(lena):
        for j in range(lenb):
            if a[i] == b[j]:

                c[i + 1][j + 1] = c[i][j] + 1
                pp[i + 1][j + 1][0] = pp[i][j][0] + a[i]
                pp[i + 1][j + 1][1] = pp[i][j][1] + b[j]

            elif c[i + 1][j] > c[i][j + 1]:
                c[i + 1][j + 1] = c[i + 1][j]
                pp[i + 1][j + 1][0] = pp[i + 1][j][0] + '#'
                pp[i + 1][j + 1][1] = pp[i + 1][j][1] + b[j]

            else:
                c[i + 1][j + 1] = c[i][j + 1]
                pp[i + 1][j + 1][0] = pp[i][j + 1][0] + a[i]
                pp[i + 1][j + 1][1] = pp[i][j + 1][1] + '#'

    out_stra = pp[lena][lenb][0]
    out_strb = pp[lena][lenb][1]

    assert len(out_stra) == len(out_strb)

    match_char_index_a = []
    match_char_index_b = []
    char_index_a = 0
    char_index_b = 0
    for char_index in range(len(out_stra)):
        if out_strb[char_index] == out_stra[char_index] and out_stra[char_index] != '#':
            match_char_index_b.append(char_index_b)
            match_char_index_a.append(char_index_a)
        if out_strb[char_index] != '#':
            char_index_b += 1
        if out_stra[char_index] != '#':
            char_index_a += 1

    return c[lena][lenb], match_char_index_a, match_char_index_b


def sub_word_for_buwei(word, buweis):
    ori_word = word
    for buwei in buweis:
        buwei = ori_word[buwei[0]:buwei[1]]
        word = word.replace(buwei, '#')
    if '#' not in word:
        return word
    new_word = ''
    for index, char in enumerate(word):
        if index == 0:
            new_word += char
        else:
            if word[index] == '#' and new_word[-1] == '#':
                continue
            else:
                new_word += char
    return new_word


def remove_duplication_index(ys_indexs: list, used_indexs):
    # TODO 可以对迭代算法进行优化
    ys_indexs = sorted(ys_indexs, key=lambda x: x[0][0])
    used_indexs = sorted(used_indexs, key=lambda x: x[0][0])

    if len(used_indexs) == 0:
        used_indexs = ys_indexs
        return used_indexs

    append_indexs = []

    for ys_index in ys_indexs:
        ys_index, ys_tag = ys_index
        is_duplicated = False
        for used_index in used_indexs:
            used_index, _ = used_index
            if is_over(ys_index, used_index) != 0:
                is_duplicated = True
                break
        if not is_duplicated:
            append_indexs.append([ys_index, ys_tag])

    [used_indexs.append(ys_index_pair) for ys_index_pair in append_indexs]
    return used_indexs


def remove_duplicate(item_list):
    item_set = set()
    result_item_list = []
    for item in item_list:
        item_str = str(item)
        if item_str not in item_set:
            item_set.add(item_str)
            result_item_list.append(item)
    return result_item_list


def render_html(labels, sen):
    '''
    可视化句子标签效果，使用不同的背景颜色表示不同的标签
    :param labels:[[s,e],[l1##,l2##,l3##]]
    :param sen:
    :return:
    '''
    color_dict = {

        "KSSJ": "rgba(199,21,133, 0.5)",
        "CXSJ": "rgba(218,112,214, 0.5)",
        "TIZ": "rgba(127, 255, 0, 0.5)",
        "PL": "rgba(139,0,139, 0.5)",
        "DIGIT": "rgba(0,0,155, 0.5)",
        "UNIT": "rgba(25,25,0, 0.5)",
        "LCTS": "rgba(0,0,255, 0.5)",
        "YYPL": "rgba(25,25,212, 0.5)",
        "SRFF": "rgba(25,25,212, 0.5)",

        "ZZ": "rgba(220,20,60, 0.5)",
        "YXZZ": "rgba(255,240,24, 0.5)",

        "BW": "rgba(255,182,193)",
        "JC": "rgba(25, 21, 21, 0.5)",
        "JY": "rgba(25, 210, 21, 0.5)",
        "JB": "rgba(25, 210, 201, 0.5)",
        "SS": "rgba(0, 21, 225, 0.5)",
        "YW": "rgba(25, 21, 100, 0.5)",

        "ZLS": "rgba(199,21,133, 0.5)",
        "ZDS": "rgba(218,112,214, 0.5)",
        "YXJC": "rgba(127, 255, 0, 0.5)",
        "XDTJC": "rgba(139,0,139, 0.5)",
        "SYSJC": "rgba(0,0,155, 0.5)",
        "BLJC": "rgba(25,25,0, 0.5)",
        "NJJC": "rgba(0,0,255, 0.5)",
        "RYQK": "rgba(25,25,212, 0.5)",
        "YB": "rgba(25,25,212, 0.5)",

    }
    html_template = r'<span style="background-color:%s">%s</span>'
    htmls = []
    tags = ["NULL"] * len(sen)
    for index, label_item in enumerate(labels):
        label_index = label_item[0]
        tag = label_item[1]
        for i in range(label_index[0], label_index[1]):
            tags[i] = tag

    start = 0
    pre_tag = tags[0]
    for tag_index, tag in enumerate(tags):
        # 当前句子如果有标签的话，打上相应的背景颜色
        if tag == pre_tag:
            continue
        else:
            sub_sen = sen[start:tag_index]
            if pre_tag in color_dict:
                # TODO 同一个句子可能有不同的标签，需要想一下这种情况如何处理
                html_p = html_template % (color_dict[pre_tag], sub_sen)
            else:
                html_p = sub_sen
            start = tag_index
            pre_tag = tag
        htmls.append(html_p)
    sub_sen = sen[start:len(sen)]
    tag = tags[start]
    if tag in color_dict:
        # TODO 同一个句子可能有不同的标签，需要想一下这种情况如何处理
        html_p = html_template % (color_dict[tag], sub_sen)
    else:
        html_p = sub_sen
    htmls.append(html_p)

    htmls.append("<br/>")
    html = "".join(htmls)
    # html = "&nbsp&nbsp".join(htmls)
    return html


def collection_index_tag_by_sen_index(sen_index, index_tags):
    from copy import deepcopy
    index_tags = deepcopy(index_tags)
    new_index_tags = []
    for index, tag in index_tags:
        if is_over(sen_index, index):
            index = list(index)
            index[0] = index[0] - sen_index[0]
            if index[0] < 0:
                index[0] = 0
            index[1] = index[1] - sen_index[0]
            if index[1] > sen_index[1] - sen_index[0]:
                index[1] = sen_index[1] - sen_index[0]
            new_index_tags.append([index, tag])
    return new_index_tags


def normal_str(old_str):
    import unicodedata
    new_str = []
    for char in old_str:
        new_char = unicodedata.normalize("NFKC", char)
        if len(new_char) != len(char):
            new_char = " "
        new_str.append(new_char)
    new_str = "".join(new_str)
    new_str = new_str.lower()
    return new_str


def read_json_list(file_path):
    from tqdm import tqdm

    in_f = open(file_path, "r", encoding="utf8")
    count = 0
    while 1:
        buffer = in_f.read(8 * 1024 * 1024)
        if not buffer:
            break
        count += buffer.count('\n')
    in_f.close()

    in_f = open(file_path, "r", encoding="utf8")
    json_list = []

    for line in tqdm(in_f, total=count):
        if line.startswith(u'\ufeff'):
            line = line.encode('utf8')[3:].decode('utf8')
        try:
            line = json.loads(line)
        except:
            line = eval(line)
        json_list.append(line)

    return json_list


def save_json_list(file_path, json_list):
    from tqdm import tqdm
    with open(file_path, 'w', encoding='utf8') as f:
        for json_object in tqdm(json_list, total=len(json_list)):
            json_str = json.dumps(json_object, ensure_ascii=False)
            json_str = json_str + "\n"
            f.write(json_str)


def hit_pattern(pattern, word):
    result = re.findall(pattern, word)
    if result != None and len(result) >= 1:
        return True
    return False


def reformat_emr_tools_result(json_object):
    gx = json_object["GX"]
    ys = json_object["YS"]
    entities = []
    relations = []
    for key in ys:
        for tag in ys[key]:
            for index in ys[key][tag]:
                entities.append([index, tag])

    for key in gx:
        entity_key = key[0:-2] + "YS"
        for tag in gx[key]:
            for relation in gx[key][tag]:
                from_entity_id, to_entity_id, _ = relation
                from_entity = [ys[entity_key][tag][from_entity_id], tag]
                to_entity = [ys[entity_key][tag][to_entity_id], tag]
                relations.append([from_entity, to_entity])
    return entities, relations


def to_jingling(json_object, txt_dir, json_dir, file_name, tag_name_map=None, max_len=150):
    if not os.path.exists(txt_dir):
        os.mkdir(txt_dir)

    if not os.path.exists(json_dir):
        os.mkdir(json_dir)

    txt_path = "%s/%s.txt" % (txt_dir, file_name)
    json_path = "%s/%s.json" % (json_dir, file_name)

    json_object["id"] = file_name

    sen_text = json_object["xbs"]
    sen_text = sen_text.replace("\n", " ")
    sen_text = sen_text.replace("\r", " ")
    sen_text = normal_str(sen_text)
    doc_indexs = doc_2_sens(sen_text, max_len, is_overlap=True)
    json_object["sen_index"] = doc_indexs

    # TODO 生成新的content
    lines = []
    content_indexs = []
    end_index = 0
    for sen_index in doc_indexs:
        lines.append(sen_text[sen_index[0]:sen_index[1]])
        sen_len = sen_index[1] - sen_index[0]
        content_index = [0, 0]
        content_index[0] = end_index
        content_index[1] = end_index + sen_len
        end_index = end_index + sen_len + 1
        content_indexs.append(content_index)

    content = "\n".join(lines)

    # TODO entities的序号映射为新的序号
    text_id_map = [-1] * len(sen_text)
    for content_index, sen_index in zip(content_indexs, doc_indexs):
        for i in range(0, sen_index[1] - sen_index[0]):
            text_id_map[i + sen_index[0]] = i + content_index[0]
    text_id_map[0] = 0
    for i in range(1, len(text_id_map)):
        if text_id_map[i] == -1:
            text_id_map[i] = text_id_map[i - 1]

    json_object["file_path"] = json_path
    json_object["path"] = txt_path
    json_object["labeled"] = False
    json_object["time_labeled"] = 0
    json_object["content"] = content
    index_tags = json_object["entities"]

    json_object["outputs"] = {}
    json_object["outputs"]["annotation"] = {}
    relations = [""]
    json_object["outputs"]["annotation"]["R"] = relations
    items = [""]
    json_object["outputs"]["annotation"]["T"] = items
    json_object["outputs"]["annotation"]["E"] = []
    json_object["outputs"]["annotation"]["A"] = []
    for item in index_tags:
        index, tag = item
        if tag_name_map != None:
            name = tag_name_map[tag]
        else:
            name = tag

        start = text_id_map[index[0]]
        end = start + index[1] - index[0]
        new_item = {"start": start, "end": end, "attributes": [], "id": len(items),
                    "type": "T", "name": name, "value": content[start:end]}
        items.append(new_item)
    pred_gx = json_object["relations"]
    for pred_gx_temp in pred_gx:
        pred_from_ys, pred_to_ys = pred_gx_temp
        pred_from_index, pred_from_key = pred_from_ys
        pred_to_index, pred_to_key = pred_to_ys
        from_index = -1
        to_index = -1
        for id, item in enumerate(index_tags):
            index, tag = item
            if is_over(index, pred_from_index) == 5:
                from_index = id + 1
            if is_over(index, pred_to_index) == 5:
                to_index = id + 1
        if from_index != -1 and to_index != -1:
            relation = {"name": "属性", "from": from_index, "to": to_index, "arg1": "Arg1", "arg2": "Arg2"}
            relations.append(relation)

    save_txt(txt_path, content)
    save_json(json_path, json_object)


def seperate_sample(json_object, max_len=150):
    sen_text = json_object["xbs"]
    entities = json_object["entities"]
    relations = json_object["relations"]
    sen_tags = json_object["sen_tag"]
    sen_indexs = json_object["sen_index"]
    sen_text = sen_text.replace("\n", " ")
    sen_text = sen_text.replace("\r", " ")
    sen_text = normal_str(sen_text)

    doc_indexs = doc_2_sens(sen_text, max_len, is_overlap=True)

    sample_list = []
    for doc_index in doc_indexs:
        xbs = sen_text[doc_index[0]:doc_index[1]]
        temp_entities = []
        temp_relations = []
        temp_sen_tags = []
        temp_sen_indexs = []
        miss_count = 0

        def update_entity(entity_index, doc_index):
            entity_index_start = entity_index[0] - doc_index[0]
            if entity_index_start <= 0:
                entity_index_start = 0
            entity_index_end = entity_index[1] - doc_index[0]
            if entity_index_end >= doc_index[1] - doc_index[0]:
                entity_index_end = doc_index[1] - doc_index[0]
            return [entity_index_start, entity_index_end]

        for entity in entities:
            entity_index, entity_tag = entity
            if is_over(entity_index, doc_index):
                temp_entity_index = update_entity(entity_index, doc_index)
                temp_entities.append([temp_entity_index, entity_tag])

        for relation in relations:
            entity_from, entity_to = relation
            entity_from_index, entity_from_tag = entity_from
            entity_to_index, entity_to_tag = entity_to
            if is_over(entity_from_index, doc_index) and is_over(entity_to_index, doc_index):
                temp_entity_from_index = update_entity(entity_from_index, doc_index)
                temp_entity_to_index = update_entity(entity_to_index, doc_index)
                temp_relations.append(
                    [[temp_entity_from_index, entity_from_tag], [temp_entity_to_index, entity_to_tag]])
            elif is_over(entity_from_index, doc_index):
                miss_count += 1

        for sen_tag, sen_index in zip(sen_tags, sen_indexs):
            if is_over(sen_index, doc_index):
                temp_sen_index = update_entity(sen_index, doc_index)
                temp_sen_tags.append(sen_tag)
                temp_sen_indexs.append(temp_sen_index)

        temp_json_object = {"xbs": xbs, "sen_index": temp_sen_indexs, "sen_tag": temp_sen_tags,
                            "entities": temp_entities, "relations": temp_relations}
        sample_list.append(temp_json_object)
    return sample_list, miss_count


def index_all(word, sentence):
    span_list = []
    for a in re.finditer(word, sentence):
        span_list.append(list(a.span()))
    return span_list


def xml_reader(file_path):
    import xlrd
    workbook = xlrd.open_workbook(file_path, on_demand=True)  # 打开文件
    sheet_name = workbook.sheet_names()  # 所有sheet的名字
    sheets = workbook.sheets()  # 返回可迭代的sheets对象
    result_dict = {}
    for i, sheet in enumerate(sheets):
        result_lines = []
        nrows = workbook.sheet_by_index(i).nrows
        ncols = workbook.sheet_by_index(i).ncols
        for p in range(nrows):
            line = {}
            for q in range(ncols):
                try:
                    str_value = workbook.sheet_by_index(i).cell_value(p, q)
                    line[q] = str_value
                except:
                    pass
            result_lines.append(line)
        result_dict[sheet.name] = result_lines
    return result_dict


def csv_reader(filepath, sep=","):
    import pandas as pd

    # 读取整个csv文件
    csv_data = pd.read_csv(filepath, sep=sep)
    return csv_data.to_dict("records")


def read_pkl(file_path):
    import pickle
    max_bytes = 2 ** 31 - 1
    bytes_in = bytearray(0)
    input_size = os.path.getsize(file_path)
    with open(file_path, 'rb') as f_in:
        for _ in range(0, input_size, max_bytes):
            bytes_in += f_in.read(max_bytes)
    result = pickle.loads(bytes_in)
    return result


def save_pkl(file_path, json_object):
    import pickle
    max_bytes = 2 ** 31 - 1
    data = json_object
    bytes_out = pickle.dumps(data)
    with open(file_path, 'wb') as f_out:
        for idx in range(0, len(bytes_out), max_bytes):
            f_out.write(bytes_out[idx:idx + max_bytes])


def plot_word_cloud(file_path, words, font_path=r'C:\Windows\Fonts\simsun.ttc'):
    from wordcloud import WordCloud
    wc = WordCloud(
        # 设置字体，不指定就会出现乱码
        # 设置背景色
        font_path=font_path,
        background_color='white',
        # 设置背景宽
        width=500,
        # 设置背景高
        height=350,
        # 最大字体
        max_font_size=50,
        # 最小字体
        min_font_size=10,
        mode='RGBA',
        max_words=2000,
        # colormap='pink'
        collocations=False
    )
    # 产生词云
    result = " ".join(words)
    wc.generate(result)
    # 保存图片
    wc.to_file(file_path)  # 按照设置的像素宽高度保存绘制好的词云图，比下面程序显示更清晰

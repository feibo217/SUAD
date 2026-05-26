import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

def find_x_for_y(interp, y):            #得到曲线与目标y值交点
    x_range = np.linspace(interp.x.min(), interp.x.max(), 2000)
    y_values = interp(x_range)
    idx = np.argmin(np.abs(y_values - y))
    return round(x_range[idx])

def draw_line(round_list, ax, name_of_alg, color_index, datas, marker, fmt = '-'):                   #方法的名称、计算数据的标准差和均值
    color=colors_fig[color_index]

    avg=np.mean(datas,axis=0).round(4)
    std=np.std(datas,axis=0).round(4)
    # 这里x为总预算，每轮预算这里修改
    x = np.array(round_list)*200 
    linear_interpolator = interp1d(x, avg, kind='linear')
    intersections = find_x_for_y(linear_interpolator, 0)

    ax.errorbar(round_list, avg, yerr=std, fmt=fmt, color=color, label=name_of_alg, linewidth=2,
                ecolor=color, elinewidth=1.5, capsize=5, alpha=1, marker=marker, markersize=10)               # 设置误差棒的颜色、宽度和端点大小
    print(f'{name_of_alg}:{avg}')
    return intersections

def load_data(metric, file_path, start_round, end_round, repeat = 1):
    repeated_result = []

    for i in range(repeat):
        data = pd.read_csv(f'{file_path}_{i+1}/AL_results.csv')[metric].to_numpy()
        # data = pd.read_csv(f'{file_path}/AL_results.csv')[metric].to_numpy()

        # 只保留从start_round到end_round的数据
        data = data[start_round:end_round + 1]

        repeated_result.append(data)

    return repeated_result

# colors = [ #颜色
#     '#413344',
#     '#a662a8',
#     '#8a508f',
#     '#6e8da9',
#     '#91bcdd',
#     '#bc5090',
#     '#8a9a65',
#     '#ff8531',
#     '#b60033',    
# ]

# colors_fig = [ #颜色
#     '#c7522a',  
#     '#b8cdab',
#     '#fbf2c4',
#     '#e5c185',
#     '#d68a58',

# ]

colors_fig = [ #颜色
    '#d4738b',  
    '#958601',#UNIFORM
    '#00a088',#MARGIN
    '#648d9d',#KMEANS 
    '#d9baa9',#CAL
    '#5555a5',#CAL
    '#bc5090',
    '#8a9a65',
    '#ff8531',
    '#b60033',    
]

font1 = {'family' : 'Arial', 'weight' :  500, 'size': 14,}            #折线图 字体外观
font_title = {'family' : 'Arial','weight' : 600 ,'size': 20}         #字体外观  weight 100-900 粗细
font_title_samplesize = {'family' : 'Arial','weight' : 600 ,'size': 20}         #字体外观  weight 100-900 粗细

# 选择要绘制的指标曲线
metric = 'AUC'      # AUC, PRC, Accuracy, Precision, Sensitivity, Specificity, F1, Recall
start_round = 1
end_round = 10       # 5 / 10
round_list = list(range(start_round, end_round + 1))


budget = 2000
filtered_data_1 = load_data(metric, r'checkpoints\AL\KMeans__0', start_round, end_round, repeat = 1)
# filtered_data_2 = load_data(metric, r'checkpoints\AL\alpha_mix\alpha_mix__0_DA', start_round, end_round, repeat = 1)
filtered_data_3 = load_data(metric, r'checkpoints\AL\margin__0', start_round, end_round, repeat = 1)
# filtered_data_4 = load_data(metric, r'che/ckpoints\AL\Typiclust\Typiclust__0', start_round, end_round, repeat = 2)
filtered_data_5 = load_data(metric, r'checkpoints\AL\SUAD_1__0', start_round, end_round, repeat = 1)
# filtered_data_6 = load_data(metric, r'checkpoints\AL\SUAD\SUAD_1__0_nonDA', start_round, end_round, repeat = 1)
# filtered_data_7 = load_data(metric, r'checkpoints\AL\SUAD\SUAD_1__0_DA_KMeans', start_round, end_round, repeat = 1)
# filtered_data_8 = load_data(metric, r'checkpoints\AL\SUAD\SUAD_1__0_DA', start_round, end_round, repeat = 1)
# filtered_data_9 = load_data(metric, r'checkpoints\AL\SUAD\SUAD_1__0_KMeans_pseudo', start_round, end_round, repeat = 1)

# filtered_data_10 = load_data(metric, r'checkpoints\AL\SUAD++\SUAD_1__0_++', start_round, end_round, repeat = 1)
filtered_data_11 = load_data(metric, r'checkpoints\AL\uniform__0', start_round, end_round, repeat = 1)

# 绘制折线图
fig, axes = plt.subplots(1, 1 , figsize=(8,6))  
# marker: 指定散点的形状 'o'（圆）、's'（正方形）、'^'（三角形向上）、',' - 像素、'x' - 十字、'+' - 加号、'd' - 菱形、'D' - 宽菱形、'p' - 五角星、'*' - 星星、'8' - 咖啡豆形状
'''
. 代表点标记
, 代表像素标记
o 代表圆形标记
v 代表下三角标记
^ 代表上三角标记
< 代表左三角标记
> 代表右三角标记
s 代表正方形标记
p 代表五边形标记
* 代表星形标记
h 代表六边形 1 标记
H 代表六边形 2 标记
+ 代表加号标记
x 代表叉号标记
D 代表菱形标记
d 代表瘦菱形标记
'''
FSL_samples = []
FSL_samples.append(draw_line(round_list, axes, 'KMeans-DA', 0, filtered_data_1, marker='o' , fmt = '--'))
# FSL_samples.append(draw_line(round_list, axes, 'alpha_mix-DA', 3, filtered_data_2 , marker='x' , fmt = '--'))
FSL_samples.append(draw_line(round_list, axes, 'Margin-DA', 1, filtered_data_3 , marker='v' , fmt = '--'))
# FSL_samples.append(draw_line(round_list, axes, 'Typiclust-DA', 0, filtered_data_4 , marker='H' , fmt = '--'))
FSL_samples.append(draw_line(round_list, axes, 'Uniform-DA', 2, filtered_data_5, marker='H' , fmt = '--'))

# FSL_samples.append(draw_line(round_list, axes, 'SUDA-nonDA', 3, filtered_data_6, marker='^' , fmt = '--'))
# FSL_samples.append(draw_line(round_list, axes, 'SUDA-DA-KMeans', 4, filtered_data_7, marker='^' , fmt = '--'))
# FSL_samples.append(draw_line(round_list, axes, 'SUDA-DA-HNSW', 5, filtered_data_8, marker='^' , fmt = '--'))
# FSL_samples.append(draw_line(round_list, axes, 'SUDA-DA-KMeans_pseudo', 6, filtered_data_9, marker='^' , fmt = '--'))

# FSL_samples.append(draw_line(round_list, axes, 'SUDA-DA++', 2, filtered_data_10, marker='^' , fmt = '--'))
FSL_samples.append(draw_line(round_list, axes, 'SUDA-DA++_pseudo', 4, filtered_data_11, marker='^' , fmt = '--'))



axes.spines['top'].set_visible(False)
axes.spines['right'].set_visible(False)
axes.set_xticks(round_list)  
axes.set_xticklabels(round_list, fontdict=font1)  
axes.tick_params(axis='y', labelsize=14) 

# axes.set_title(f'Base Learner Ablation-{metric}', fontdict=font_title, pad=20)  
# axes.set_title(f'SHIFT-AL Ablation-{metric}', fontdict=font_title, pad=20)  
axes.set_title(f'GDSC2 AL Performance - {metric}', fontdict=font_title, pad=20) 

axes.set_xlabel('Active Learning Cycle', fontdict=font1)
axes.set_ylabel(f'{metric}', fontdict=font1)

axes.legend(loc='lower right', #右下角
            prop=font1,
            frameon=True,      #是否显示图例的边框
            fancybox=True,     #圆角
            labelspacing=1,  #图例项之间的垂直间距
            handlelength=2.5,  #图例项标记的长度
            handletextpad=1.5, #标记和文本之间的间距
            columnspacing=1.0  #列之间的间距
            )



axes.spines['top'].set_visible(False)
axes.spines['right'].set_visible(False)
plt.tight_layout()  # 调整布局
plt.show()
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# -------------------------------------------------------------------
# 1. 字体与 Nature 风格全局设置
# -------------------------------------------------------------------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学字体匹配 Times New Roman
plt.rcParams['font.size'] = 8.5
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['axes.labelsize'] = 7.5
plt.rcParams['xtick.labelsize'] = 7.5
plt.rcParams['ytick.labelsize'] = 7.5
plt.rcParams['axes.linewidth'] = 0.8

# -------------------------------------------------------------------
# 2. 数据路径与标签定义
# -------------------------------------------------------------------
data_paths = {
    'Precipitation': r'E:\马凯\H盘\数据转移\python figure\20260725Arcgis复现\2023pre_clip.tif',
    'Temperature': r'E:\马凯\H盘\数据转移\python figure\20260725Arcgis复现\2023tep_clip.tif',
    'NPP': r'E:\马凯\H盘\数据转移\python figure\20260725Arcgis复现\2025npp_clip.tif',
    'DEM': r'E:\马凯\H盘\数据转移\python figure\20260725Arcgis复现\dem_clip.tif',
    'LCZ': r'E:\马凯\H盘\数据转移\python figure\20260725Arcgis复现\2020lcz_clip.tif'
}

variable_labels = {
    'Precipitation': 'Precipitation (mm/year)',
    'Temperature': 'Temperature (°C)',
    'NPP': 'NPP (g C m$^{-2}$ yr$^{-1}$)',
    'DEM': 'Elevation (m)',
    'LCZ': 'LCZ Class'
}


def read_raster_data(filepath):
    """读取 GeoTIFF 数据并展平为一维数组，自动过滤 NoData 值和 NaN"""
    with rasterio.open(filepath) as src:
        data = src.read(1).astype(float)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        valid_data = data[~np.isnan(data)]
        return valid_data


# 读取数据
data_dict = {}
for var_name, path in data_paths.items():
    print(f"正在读取 {var_name}...")
    data_dict[var_name] = read_raster_data(path)

# -------------------------------------------------------------------
# 3. 精确配色与布局
# -------------------------------------------------------------------
HIST_COLOR = '#2d8a53'
CDF_COLOR = '#164a27'
MEDIAN_COLOR = '#d91d64'
IQR_COLOR = '#fcdce7'

variables = list(data_paths.keys())
num_vars = len(variables)

# 画布大小与网格间距
fig = plt.figure(figsize=(13.0, 4.5), dpi=300)
gs = gridspec.GridSpec(2, num_vars, height_ratios=[1, 1], hspace=0.38, wspace=0.38)

# -------------------------------------------------------------------
# 4. 循环绘图
# -------------------------------------------------------------------
for i, var in enumerate(variables):
    data = data_dict[var]
    q25, median, q75 = np.percentile(data, [25, 50, 75])

    # ================= 第一行：直方图 (Histogram) =================
    ax_hist = fig.add_subplot(gs[0, i])

    # 1. IQR 阴影与中位数线
    ax_hist.axvspan(q25, q75, color=IQR_COLOR, alpha=0.7, zorder=1)
    ax_hist.axvline(q25, color=MEDIAN_COLOR, linestyle='--', linewidth=0.85, zorder=2)
    ax_hist.axvline(q75, color=MEDIAN_COLOR, linestyle='--', linewidth=0.85, zorder=2)
    ax_hist.axvline(median, color=MEDIAN_COLOR, linestyle='-', linewidth=1.3, zorder=3)

    # 2. 直方图绘制
    if var == 'LCZ':
        bins = np.arange(np.nanmin(data) - 0.5, np.nanmax(data) + 1.5, 1)
        ax_hist.hist(data, bins=bins, color=HIST_COLOR, edgecolor='none', zorder=4, rwidth=0.8)
    else:
        ax_hist.hist(data, bins=50, color=HIST_COLOR, edgecolor='none', zorder=4)

    # 3. Y轴格式设置：彻底取消顶部 x10^N 标识，直接显示 0~500 刻度
    ax_hist.ticklabel_format(style='plain', axis='y') # 禁用科学计数法和顶部 multiplier 标签
    ax_hist.set_ylim(0, 500000)
    ax_hist.set_yticks([0, 200000, 400000, 600000, 800000, 1000000,1200000])
    ax_hist.set_yticklabels(['0', '100', '200', '300', '400', '500','600'])

    # 坐标轴细节设置
    ax_hist.set_xlabel(variable_labels[var], labelpad=3)
    if i == 0:
        ax_hist.set_ylabel('Sample\nCount', labelpad=4)

    # 精确配置 X 轴刻度
    if var == 'Precipitation':
        ax_hist.set_xlim(0, 1500)
        ax_hist.set_xticks([0, 500, 1000, 1500])
    elif var == 'Temperature':
        ax_hist.set_xlim(-15, 25)
        ax_hist.set_xticks([-10, 0, 10, 20])
    elif var == 'NPP':
        ax_hist.set_xlim(-1.0, 2)
        ax_hist.set_xticks([-1.0,0, 1, 2])
    elif var == 'DEM':
        ax_hist.set_xlim(-4000, 8000)
        ax_hist.set_xticks([-4000,0, 4000, 8000])
    elif var == 'LCZ':
        ax_hist.set_xticks([0, 5, 10, 15])

    ax_hist.grid(True, linestyle=':', linewidth=0.5, color='#cccccc', alpha=0.7)
    ax_hist.tick_params(direction='in', top=True, right=True, length=3, width=0.6)

    # ================= 第二行：累积概率 (CDF) =================
    ax_cdf = fig.add_subplot(gs[1, i])

    sorted_data = np.sort(data)
    y_vals = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

    ax_cdf.axvspan(q25, q75, color=IQR_COLOR, alpha=0.7, zorder=1)
    ax_cdf.axvline(q25, color=MEDIAN_COLOR, linestyle='--', linewidth=0.85, zorder=2)
    ax_cdf.axvline(q75, color=MEDIAN_COLOR, linestyle='--', linewidth=0.85, zorder=2)
    ax_cdf.axvline(median, color=MEDIAN_COLOR, linestyle='-', linewidth=1.3, zorder=3)

    step = max(1, len(sorted_data) // 2000)
    ax_cdf.plot(sorted_data[::step], y_vals[::step], color=CDF_COLOR, linewidth=1.6, zorder=4)

    ax_cdf.set_xlabel(variable_labels[var], labelpad=3)
    if i == 0:
        ax_cdf.set_ylabel('Cumulative\nProbability', labelpad=4)

    # 第二行 CDF X 轴刻度与第一行严格保持一致
    if var == 'Precipitation':
        ax_cdf.set_xlim(0, 1500)
        ax_cdf.set_xticks([0, 500, 1000, 1500])
    elif var == 'Temperature':
        ax_cdf.set_xlim(-15, 25)
        ax_cdf.set_xticks([-10, 0, 10, 20])
    elif var == 'NPP':
        ax_cdf.set_xlim(-1.0, 2)
        ax_cdf.set_xticks([-1.0,0, 1.0, 2.0])
    elif var == 'DEM':
        ax_cdf.set_xlim(-4000, 8000)
        ax_cdf.set_xticks([-4000,0, 4000, 8000])
    elif var == 'LCZ':
        ax_cdf.set_xticks([0, 5, 10, 15])

    ax_cdf.set_ylim(-0.02, 1.02)
    ax_cdf.grid(True, linestyle=':', linewidth=0.5, color='#cccccc', alpha=0.7)
    ax_cdf.tick_params(direction='in', top=True, right=True, length=3, width=0.6)

# -------------------------------------------------------------------
# 5. 标题与底部图例美化
# -------------------------------------------------------------------
fig.suptitle(r"$\mathbf{(f)\ Situating\ the\ study\ area\ within\ macro-environmental\ gradients}$",
             x=0.04, y=0.97, fontsize=10.5, ha='left', fontfamily='Times New Roman')

legend_elements = [
    Line2D([0], [0], color=MEDIAN_COLOR, lw=1.5, label='Median of the study area'),
    Patch(facecolor=IQR_COLOR, edgecolor=MEDIAN_COLOR, linestyle='--', linewidth=0.8, alpha=0.7,
          label='Interquartile range (IQR) of the study area')
]

fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.04),
           ncol=2, frameon=False, fontsize=7.5, handlelength=2.5, handleheight=1.2)

plt.subplots_adjust(top=0.88, bottom=0.22, left=0.10, right=0.98)

# -------------------------------------------------------------------
# 6. 保存高质量图片
# -------------------------------------------------------------------
plt.savefig('environmental_gradients_nature_style.png', dpi=600, bbox_inches='tight')
plt.savefig('environmental_gradients_nature_style.svg', bbox_inches='tight')
plt.show()
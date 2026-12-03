# SLAR_GD

Structure- and Literature-Aware Ranking of Gene–Disease Associations.

本仓库提供最终模型代码、论文图件及正式实验结果。对比方法仅提供原始评价结果与指标来源，不包含其实现、训练入口、专用预训练模型或权重。

## 内容

- `src/mfgh_gda/`：最终模型、特征、排序及论文分析。
- `run_py/`：主模型与消融、敏感性、归因、案例和外部队列入口。
- `results/publication/`：论文比较表及指标来源。
- `results/baselines/<method>/metrics.json`：十种对比方法的六项指标和原始文件索引。
- `manuscript/figures/`：当前论文图件与绘图代码。
- `requirements/`：主模型分析的可选环境。

模型版本为 `sirer-rank256-30-v1`，包含6项结构、16项文献PCA、1项覆盖标记和7项陈述属性，共30项。GO/PPI/HPO不作为最终分类器输入；公共特征提供器读取的固定辅助数据接口保留。

## 安装

使用Python 3.10.11和独立环境：

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 主实验

```bash
python run_py/61_run_rank256_layered_ablation.py --experiment all --folds 10 --seed 20260826 --threads 4 --workers 1 --output-dir results/reproduction_main
python run_py/query.py --disease C0007120 --top 20
```

主实验AP为0.4427402112365302。敏感性实验使用自己的参考设置，结果不能替换主实验参考值。新实验使用独立的 `results/reproduction_*` 输出目录。

## 数据下载与还原

本仓库包含代码、论文图件和十种对比方法的正式结果索引。完整数据、模型权重和逐折结果通过仓库Releases附件提供。先下载同一版本的全部 `slar_gd_model_assets_*.zip`，然后在仓库根目录执行：

```bash
python tools/restore_assets.py --archive-dir /path/to/downloaded_assets
python -B tools/check_release.py --hashes
```

压缩包可以逐个正常解压，也可用脚本统一校验并还原。不要把大附件上传到普通代码文件列表。COSMIC完整原始下载按来源条款单独获取，详见DATA.md。

## Reproduction notes

Download and restore the release assets before training or reading full rankings. The repository includes the final-model implementation and published comparison results. Baseline implementations and baseline model weights are excluded. Publication result archives retain their original metrics and provenance.

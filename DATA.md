完整运行数据与权重通过Releases附件提供，下载和还原方法见[DOWNLOAD_DATA.md](DOWNLOAD_DATA.md)。COSMIC完整原文件不在公开附件中，需按来源条款获取。

# 数据与第三方来源

本地目录包含当前论文所需数据。数据和第三方代码沿用各自来源的条款；本目录没有给第三方资源重新授予许可，也没有假定“可下载”等同于“可任意再分发”。

| 内容 | 本地路径 | 来源/作用 |
|---|---|---|
| 关联基准与官方CV10 | `data/raw/hergepred/`、`data/processed/hergepred/` | 研究中冻结的DisGeNET来源基准；保存关联矩阵、实体顺序及实际使用的十折 |
| 成对语义向量 | `data/processed/lore/pair_embedding_lookup.npz` | LORE提供的成对关系表示与本基准的对齐缓存；[论文](https://doi.org/10.1093/bib/bbaf070)，[原始公开数据](https://doi.org/10.5281/zenodo.14607639) |
| 陈述属性缓存 | `data/processed/lore/sirer_statement_cache.npz` | 最终模型7项显式属性的源计数缓存；语义与属性不是同一数组 |
| 对齐材料 | `data/raw/lore/`、`lore_entrez.json`、`lore_mesh.json` | 冻结CUI/MeSH/基因编号及本体映射 |
| ClinVar最终外部队列 | `data/validation/rank256_external_comparison/` | 固定的外部关联、暴露排除集合、训练配置、原参考预测与辅助关系 |
| ClinVar筛选记录 | `data/validation/rank256_external_clinvar_rcv_verified/` | VCV/RCV核查得到的最终关联及审计；[ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) |
| MalaCards案例注释 | `data/raw/malacards/` | 论文三种癌症使用的数据库导出及Elite标记来源；[MalaCards](https://www.malacards.org/) |
| COSMIC CGC v104 | `data/raw/cosmic/v104/` | [Cancer Gene Census](https://cancer.sanger.ac.uk/census)完整下载及格式说明；见下方分发处理 |
| STRING v12.5 | `data/raw/string/v12.5/` | 固定版本蛋白映射和关系文件；[STRING下载](https://string-db.org/cgi/download) |
| KEGG富集 | `results/rank256_melgene_case_study/website_exports/` | 实际ShinyGO输出、geneInfo和设置；输入Top-20/背景位于同案例目录的inputs |

## COSMIC文件

CGC完整原文件保存在原始完整目录中，用于本地复现；`.gitignore`默认排除其tar、TSV及压缩TSV，不会因普通 `git add .` 自动发布。这类文件的公开分发须按COSMIC条款处理。公开仓库读者可按来源要求获取v104文件并放回相同路径。论文使用的候选注释表及计数已保存，不需要整份CGC即可查看论文结果。

## 格式与版本

- `association.npz`及辅助关系使用SciPy稀疏矩阵格式，实体顺序以metadata为准。
- pair_embedding_lookup和statement_cache是冻结的预处理输入；训练时仍按实验设计拟合PCA，不把全数据PCA用于交叉验证。
- 全量排名数组为三维Numpy文件，最终模型分支键为 `hgb_lore_sirer_rank256`。rank=0表示已知关联已排除；未知候选从1排名。
- 全量导出中保存的PCA和HGB是面向全数据案例/查询的模型，不能当成某一交叉验证折的模型。
- 原结果JSON中的绝对路径用于历史来源记录。新运行入口应通过本仓库的相对布局或命令行参数加载数据，不要求原作者的Windows目录存在。

## 对比方法结果

本发布包仅保存十种对比方法的正式评价结果及来源记录。其源码、预训练模型、权重和训练依赖不在本包内。

# 数据公开上传操作指南（GSE 投稿与录用前准备）

*Genetics Selection Evolution*（BMC / Springer Nature）要求在 **Availability of data and materials** 中明确说明：（1）原始基因型与表型数据的获取方式或公共数据库登录号；（2）外部公共参考数据的精确出处；（3）完整分析代码的公开仓库链接。

目前，**全部 29 个核心分析与制图脚本已公开提交至 GitHub**：  
`https://github.com/CCCU-IMU/mongolian-sheep-gwas-gse`

对于本研究新生成的 **470 头绵羊 600K SNP 芯片基因型**、**蒙古羊个体表型与协变量表** 以及 **GWAS 汇总统计量（summary statistics）**，建议按以下两轨方案执行上传并在校样前补填登录号：

---

## 方案 A（推荐，最省心且完全符合 GSE 审稿要求）：Zenodo / Figshare 托管 + 审稿受控访问

适合希望在**投稿阶段先保留访问审批权、录用后一键公开获取永久 DOI** 的情形：

1. **整理上传数据包**（新建独立文件夹，剔除任何私人路径或原始采样姓名）：
   - `genotypes/four_breed_qc.{bed,bim,fam}` 与 `main_qc.{bed,bim,fam}`（PLINK 1.9 二进制，或转为 `VCF.gz` + `.tbi`）；
   - `phenotypes/samples_anonymized.tsv`、`pheno_ewe.tsv`、`pheno_lamb_growth.tsv`（使用匿名 `IID`）；
   - `summary_stats/`：全部 46 个原始性状 + 13 个衍生性状 + 3 个 mvLMM + 3 个插补区域 GWAS 汇总统计量（`.tsv.gz`）。
2. **上传至 Zenodo（https://zenodo.org）**：
   - 使用 GitHub 账号（`CCCU-IMU`）一键登录 Zenodo；
   - 点击 **New upload** → 上传打包压缩文件（Zenodo 单库免费支持最高 50 GB）；
   - 点击 **Reserve DOI** 立即获取预留 DOI（例如 `10.5281/zenodo.XXXXXXX`）；
   - 权限可先选 **Restricted access**（审稿阶段生成审稿人专属 Private Link 放入 Cover Letter），录用后一键切换为 **Open access**；
   - 将预留 DOI 填入稿件 `Availability of data and materials` 的占位符中。
3. **同步关联 GitHub 代码快照 DOI（加分项）**：
   - 在 Zenodo 账号设置中开启 `CCCU-IMU/mongolian-sheep-gwas-gse` 的 GitHub 同步，在 GitHub 发布 `v1.0.0` Release 后 Zenodo 自动为代码版本生成永久 DOI。

---

## 方案 B（国内/国际基因型专项库）：NGDC GVM 或 ENA/EVA

若课题组或基金结题要求存入基因组变异专项数据库，可在以下两库任选其一：

### 1. 国家基因组科学数据中心 GVM（国内推荐，速度最快、中文界面友好）
- 网址：https://ngdc.cncb.ac.cn/gvm/
- **准备文件**：
  - 将 `four_breed_qc` 转为标准 `Oar_v3.1` 坐标 VCF（`plink --bfile four_breed_qc --recode vcf-iid bgz --out four_breed_600k && tabix -p vcf four_breed_600k.vcf.gz`）；
  - 填写 BioProject、BioSample（物种 *Ovis aries*，品种 `Mongolian` / `Hu` / `Small-tailed Han` / `East Friesian`）与 GVM 元数据模板（Excel）。
- **步骤**：登录 CNCB/NGDC → 创建 **BioProject**（获得 `PRJCAXXXXXX`）→ 创建 **BioSample** → 在 **GVM** 提交 `VCF.gz` 及 `md5` 校验码 → 选择“录用后公开（Controlled release until publication）” → 获取 **GVM Accession**（如 `GVMXXXXXX`），填入稿件声明。

### 2. 欧洲变异档案库 EVA（EMBL-EBI，国际最通用）
- 网址：https://www.ebi.ac.uk/eva/?Submit-Data
- **准备文件**：
  - 必须使用 **参考基因组一致的 REF 等位基因**（可用 `bcftools norm -f Oar_v3.1.fa -c s` 核对）并附带 `bgzip + tabix` 索引；
  - 填写 EVA Metadata Spreadsheet（含 Project、Analysis、Sample 与 File 四个工作表）。
- **步骤**：运行官方 `eva-sub-cli` 校验 VCF 与元数据 → 上传至 EVA FTP/Globus → 获取 **Project Accession**（`PRJEBXXXXXX`，与本文引用的湖羊 300 WGS `PRJEB94328` 同库同格式）→ 填入稿件声明。

---

## 投稿前稿件替换清单

在 `Manuscript_GSE_Full_Draft.docx` 的 **Declarations → Availability of data and materials** 中，已完成：
- ✅ 公开代码仓库 URL：`https://github.com/CCCU-IMU/mongolian-sheep-gwas-gse`
- ✅ 全部外部公共数据登录号与出处（`PRJEB94328`、`doi:10.5713/ab.250716`、NGDC iSheep、SheepGTEx v0）
- 🟡 待作者补齐（黄色高亮占位符）：完成上述方案 A 或方案 B 上传后，将 `[deposit accession / Zenodo DOI to be inserted prior to publication]` 替换为真实登录号或预留 DOI 即可。

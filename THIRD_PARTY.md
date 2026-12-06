# 來源與授權告示

本套件的程式碼採 MIT 授權（見 LICENSE）；倉庫目前為私有，計畫於專題繳交後公開，授權自公開發布時生效。資料集不隨程式碼授權：ACDC 為 CC BY-NC-SA 4.0（僅限非商業研究），M&Ms 與 Sunnybrook 各依其資料集條款，皆不隨倉庫發布。原始碼中的既有來源說明與引用保留。

程式依賴 PyTorch／torchvision、NumPy、SciPy、nibabel、scikit-learn、pandas、Matplotlib 等；版本見 requirements 檔，第三方依賴保留其原授權。

網頁介面（`web/`）使用 Flask（BSD-3-Clause）、Inter 字型（SIL Open Font License 1.1，全文見 `web/static/fonts/OFL_Inter.txt`）與 Lucide 圖示路徑（ISC 授權）。

## 程式碼來源聲明

本倉庫的程式碼由作者與協作工具撰寫，沒有直接複製自 GPL、AGPL 或 CC BY-NC-SA 授權的專案（包含官方評估腳本）。引用 MIT、Apache 2.0 或 BSD 授權的第三方套件作為依賴使用。公開前由 `scripts/check_release.py` 檢查，並由人工複核警告項目（清單見 `release/CHECKLIST.md`，該清單不隨公開版本發布）。

## ACDC 原資料包所附條款

下文原樣保留本機 ACDC 資料包的 LICENSE_TERMS.md。它描述資料條款，並非本套件程式碼的開源授權。本套件未附入 ACDC 資料。

The ACDC dataset is free of charge under [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) (Attribution-NonCommercial-ShareAlike).

Participants must agree to comply with the terms of CC BY-NC-SA 4.0, and also agree to the specific terms:

1) The ACDC dataset is available as free to use strictly only non-commercial scientific research purposes
2) Participants must use the following citation when referencing the ACDC dataset.
O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al.
"Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved ?" in IEEE Transactions on Medical Imaging, vol. 37, no. 11, pp. 2514-2525, Nov. 2018
doi: 10.1109/TMI.2018.2837502

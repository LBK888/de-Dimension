"""Traditional Chinese (Taiwan) -- 繁體中文（台灣）.

Terminology follows Taiwanese academic usage: 樣本 (sample), 組別 (group),
重複 (replicate), 指標 (metric), 投影 (projection), 置換檢定 (permutation
test), 交叉驗證 (cross-validation), 平衡準確率 (balanced accuracy), 信賴區間
(confidence interval), 效應量 (effect size), 離散程度 (spread / dispersion).
Names of tests and algorithms (PERMANOVA, PCA, t-SNE, SOM) are kept as they are
cited in the literature.  Placeholders in braces must survive translation
unchanged.
"""

MESSAGES: dict[str, str] = {
    # ======================================================================
    # Main window
    # ======================================================================
    "SOMTrack {version} - locomotion metrics, multivariate analysis and publication "
    "figures":
        "SOMTrack {version} － 運動指標、多變量分析與出版級圖表",
    "multivariate analysis": "多變量分析",
    "running under pythonw.exe, which cannot start worker processes, so the "
    "analysis is using one core":
        "目前以 pythonw.exe 執行，無法啟動工作行程，因此分析只使用單一核心",
    "locomotion SOM": "運動行為 SOM",
    "1  Data source": "1  資料來源",
    "2  Metrics": "2  指標",
    "3  Feature matrix": "3  特徵矩陣",
    "4  Analysis": "4  分析",
    "5  Results": "5  結果",
    "6  Compare": "6  比較",
    "7  Export": "7  匯出",
    "Log": "紀錄",
    "Ready": "就緒",
    "Back": "上一步",
    "Next": "下一步",
    "Finish": "完成",
    "&File": "檔案(&F)",
    "Save settings...": "儲存設定...",
    "Load settings...": "載入設定...",
    "Quit": "結束",
    "&Help": "說明(&H)",
    "About SOMTrack": "關於 SOMTrack",
    "Something went wrong": "發生錯誤",
    "One more thing": "還差一步",
    "Loaded {n} samples, {m} features.": "已載入 {n} 個樣本、{m} 個特徵。",
    "Pick some metrics": "請選擇指標",
    "Select at least two metrics.": "請至少選擇兩個指標。",
    "Computing metrics...": "正在計算指標...",
    "Computing {n} metrics for {t} tracks...": "正在為 {t} 條軌跡計算 {n} 個指標...",
    "{n} tracks x {m} metrics": "{n} 條軌跡 × {m} 個指標",
    " ({n} track(s) dropped as too short)": "（{n} 條軌跡因過短而略過）",
    "Running analysis...": "正在執行分析...",
    "SOM: {algorithm}, {epochs} epochs; {n} features.":
        "SOM：{algorithm}，{epochs} 個訓練週期；{n} 個特徵。",
    "Done. QE={qe:.3f}  TE={te:.3f}  purity={purity:.3f}  occupancy={occupancy:.0%}":
        "完成。量化誤差 QE={qe:.3f}  拓撲誤差 TE={te:.3f}  純度={purity:.3f}  "
        "節點佔用率={occupancy:.0%}",
    "Run the analysis first": "請先執行分析",
    "A scan re-uses the feature matrix the analysis prepared, so there has to be one. "
    "Go back to Analysis and press Run.":
        "參數掃描會沿用分析時準備好的特徵矩陣，因此必須先有一次分析結果。"
        "請回到「分析」步驟並按下執行。",
    "Cannot scan that": "無法掃描此方法",
    "Scanning {n} settings...": "正在掃描 {n} 組設定...",
    "Scanning {method} over {grid}": "正在掃描 {method}：{grid}",
    "Scanning ({i}/{n})": "掃描中（{i}/{n}）",
    "Nothing to export": "沒有可匯出的內容",
    "Run the analysis first.": "請先執行分析。",
    "Exporting to {path}...": "正在匯出至 {path}...",
    "Exporting to {path}": "匯出至 {path}",
    "Exported {n} figures, {t} tables": "已匯出 {n} 張圖、{t} 個表格",
    ", {n} video": "、{n} 段影片",
    " to {path}": "，位置：{path}",
    "Export complete": "匯出完成",
    "Wrote {n} figures and {t} tables to\n{path}\n\n"
    "SOMTrack_report.pdf holds every figure with selectable text; methods.txt is a "
    "ready-to-paste methods paragraph. RESULTS_REPORT.html gives the report in "
    "English followed by its Chinese translation.":
        "已將 {n} 張圖與 {t} 個表格寫入\n{path}\n\n"
        "SOMTrack_report.pdf 收錄所有圖表（文字可選取）；methods.txt 是可直接貼上的"
        "方法段落。RESULTS_REPORT.html 先列出英文報告，其後附上完整的中文翻譯。",
    "Save settings": "儲存設定",
    "Settings saved to {path}": "設定已儲存至 {path}",
    "Load settings": "載入設定",
    "Could not load settings": "無法載入設定",
    "Settings loaded from {path}. Re-visit the steps to apply them.":
        "已從 {path} 載入設定。請重新瀏覽各步驟以套用。",
    "Change language": "變更語言",
    "SOMTrack will use the new language the next time it starts. Restart now? "
    "Anything not saved will be lost.":
        "SOMTrack 會在下次啟動時使用新的語言。要現在重新啟動嗎？尚未儲存的內容將會遺失。",
    "A task is still running. Restart SOMTrack when it has finished.":
        "仍有工作正在執行。請在完成後再重新啟動 SOMTrack。",
    "Please close and reopen SOMTrack.": "請關閉後重新開啟 SOMTrack。",
    "A Python refactor of <i>SOM tracking_v1.2b.ijm</i> (Wang, Ho &amp; Liao, NTOU "
    "2020).<br><br>Computes locomotion and biophysical metrics from tracking "
    "coordinates, clusters them with self-organising maps and a registry of "
    "projections, and tests whether the groups really differ -- PERMANOVA, "
    "PERMDISP, the energy test and cross-validated classification against a "
    "permutation null -- before it lets a figure claim that they do.<br><br>"
    "Every run writes a conclusion report with a methods paragraph and a reference "
    "list. Figures export as editable-text PDF/SVG, 600 dpi PNG and MP4.":
        "<i>SOM tracking_v1.2b.ijm</i>（Wang、Ho &amp; Liao，國立臺灣海洋大學，2020）"
        "的 Python 重構版本。<br><br>"
        "由追蹤座標計算運動與生物物理指標，以自組織映射圖（SOM）及一系列投影方法進行"
        "分群與視覺化，並在讓圖表宣稱組別有差異之前，先以 PERMANOVA、PERMDISP、"
        "能量檢定，以及對照置換虛無分布的交叉驗證分類，檢驗組別是否真的不同。<br><br>"
        "每次執行都會產生一份結論報告，附有方法段落與參考文獻清單。圖表可匯出為"
        "文字可編輯的 PDF/SVG、600 dpi PNG 與 MP4。",
    "A task is running": "工作執行中",
    "Quit anyway and abandon the running task?": "仍要結束並放棄正在執行的工作嗎？",

    # ======================================================================
    # Shared widgets
    # ======================================================================
    "(none)": "（無）",
    "Add files...": "加入檔案...",
    "Remove selected": "移除選取項目",
    "Clear": "清除",
    "File": "檔案",
    "Group (treatment)": "組別（處理）",
    "Replicate": "重複",
    "Group and replicate are guessed from the file name; double-click a cell to "
    "correct it. Files sharing a group are one treatment; the replicate number "
    "separates repeats of that treatment.":
        "組別與重複編號是由檔名推測而來；雙擊儲存格即可修正。組別相同的檔案屬於同一個"
        "處理；重複編號用來區分同一處理的各次重複實驗。",
    "Select coordinate tables": "選擇座標表格",
    "Tables": "表格",
    "All files": "所有檔案",
    "Column mapping": "欄位對應",
    "Track ID": "軌跡 ID",
    "X position": "X 位置",
    "Y position": "Y 位置",
    "Time / frame": "時間／影格",
    "Group column (optional)": "組別欄位（選填）",
    "Replicate column (optional)": "重複欄位（選填）",
    "Area (optional)": "面積（選填）",
    "Ellipse major (optional)": "橢圓長軸（選填）",
    "Ellipse minor (optional)": "橢圓短軸（選填）",
    "Body orientation (optional)": "身體方向（選填）",
    "Mean intensity (optional)": "平均強度（選填）",
    "Intensity SD (optional)": "強度標準差（選填）",
    "Estimated diameter (optional)": "估計直徑（選填）",
    "Metric": "指標",
    "Unit": "單位",
    "What it measures": "測量內容",
    "Figures": "圖表",
    "Advanced settings": "進階設定",
    "Auto": "自動",
    "Let SOMTrack choose this from the size of your data set. The value it picked "
    "is shown beside the box and is recorded in the methods section.":
        "由 SOMTrack 依資料集大小自動決定。所選的數值會顯示在旁邊，並記錄於方法段落中。",
    "auto: {value}": "自動：{value}",

    # ======================================================================
    # 1. Data source
    # ======================================================================
    "1. Data source": "1. 資料來源",
    "Start from spot-level coordinate tables and let SOMTrack compute the locomotion "
    "metrics, or load a multi-dimensional table you already have.":
        "可從偵測點層級的座標表格開始，由 SOMTrack 計算運動指標；"
        "或直接載入你已有的多維度表格。",
    "A - Coordinate tables (compute metrics)": "A － 座標表格（計算指標）",
    "B - Multi-dimensional table (skip to clustering)": "B － 多維度表格（直接進行分群）",
    "Load demo data": "載入示範資料",
    "Generate a synthetic four-treatment swimming assay so you can try the whole "
    "workflow.": "產生一組模擬的四處理游泳實驗資料，讓你試用完整流程。",
    "First rows of the first file": "第一個檔案的前幾列",
    "Calibration and track filtering": "校正與軌跡篩選",
    "per pixel, unit": "每像素，單位",
    "Spatial scale": "空間尺度",
    "per frame, unit": "每影格，單位",
    "Time scale": "時間尺度",
    "X/Y and T columns are already in physical units": "X/Y 與 T 欄位已是物理單位",
    "Minimum spots per track": "每條軌跡最少偵測點數",
    "Central fraction of ranked values kept when averaging (the v1.2 decile "
    "filter). 1.0 uses every value. Trimming resists tracking glitches but biases "
    "the reported SD downwards.":
        "計算平均時保留的排序中段比例（即 v1.2 的十分位過濾）。1.0 表示使用所有數值。"
        "截尾可抵抗追蹤誤差，但會使報告的標準差偏低。",
    "Robust trim fraction": "穩健截尾比例",
    "Detect the pause threshold from the speed histogram": "由速度直方圖自動判定停頓門檻",
    "v1.2 used a fixed 1.5 pixel step, which does not transfer between "
    "magnifications. This splits the bimodal speed distribution instead.":
        "v1.2 使用固定的 1.5 像素步長，無法在不同放大倍率間通用。"
        "此選項改為切分雙峰的速度分布。",
    "Savitzky-Golay window in frames; 0 disables smoothing.":
        "Savitzky-Golay 平滑視窗（影格數）；0 表示不平滑。",
    "Coordinate smoothing": "座標平滑",
    "Path to a table with one row per sample...": "每個樣本一列的表格路徑...",
    "Browse...": "瀏覽...",
    "Column roles": "欄位角色",
    "Sample ID": "樣本 ID",
    "Feature columns to use": "要使用的特徵欄位",
    "Select all": "全選",
    "Select none": "全不選",
    "Select a multi-dimensional table": "選擇多維度表格",
    "Could not read the table": "無法讀取表格",
    "Loaded {rows} rows x {cols} columns from {file}":
        "已從 {file} 載入 {rows} 列 × {cols} 欄",
    "Could not read {file}: {error}": "無法讀取 {file}：{error}",
    "Could not auto-detect: {columns} -- set them in the column mapping.":
        "無法自動偵測：{columns}——請在欄位對應中手動設定。",
    "{n} file(s); columns detected automatically.": "{n} 個檔案；已自動偵測欄位。",
    "Generating demo data...": "正在產生示範資料...",
    "Demo data failed": "示範資料產生失敗",
    "Demo data written to {path}": "示範資料已寫入 {path}",
    "Add at least one coordinate table.": "請至少加入一個座標表格。",
    "Track, X, Y and time columns must all be mapped.":
        "軌跡、X、Y 與時間欄位都必須完成對應。",
    "Choose a multi-dimensional table.": "請選擇一個多維度表格。",
    "Select at least two feature columns.": "請至少選擇兩個特徵欄位。",

    # ======================================================================
    # 2. Metrics
    # ======================================================================
    "2. Locomotion metrics": "2. 運動指標",
    "Choose what to measure on each track. Metrics marked (v1.2) existed in the "
    "ImageJ macro; the rest are new. Metrics whose input columns are missing from "
    "your table are hidden.":
        "選擇要在每條軌跡上測量的項目。標示 (v1.2) 的指標源自原 ImageJ 巨集，其餘為新增。"
        "表格中缺少所需輸入欄位的指標會被隱藏。",
    "Every metric that your columns support.": "你的欄位所能支援的所有指標。",
    "A broad, low-redundancy default set.": "涵蓋面廣、重複性低的預設組合。",
    "Exactly the metrics the ImageJ macro produced, for direct comparison.":
        "與 ImageJ 巨集產出完全相同的指標，方便直接比較。",
    "Speed, acceleration and turning only.": "僅包含速度、加速度與轉向。",
    "Clear the selection.": "清除所有選取。",
    "Compute metrics": "計算指標",
    "Computed feature table": "計算出的特徵表",
    "{n} metric(s) selected": "已選擇 {n} 個指標",
    "Press 'Compute metrics' first.": "請先按下「計算指標」。",

    # ======================================================================
    # 3. Feature matrix
    # ======================================================================
    "3. Feature matrix": "3. 特徵矩陣",
    "Pick the columns that go into the clustering and decide how they are scaled. "
    "Highly correlated metrics let one behavioural axis dominate the distance, "
    "which is a common reason a SOM fails to separate treatments.":
        "選擇要納入分群的欄位，並決定縮放方式。高度相關的指標會讓單一行為面向主導距離，"
        "這是 SOM 無法區分各處理的常見原因。",
    "Preprocessing": "前處理",
    "z-score puts every metric on equal footing (recommended).\n"
    "min-max reproduces the v1.2 normalisation but is dominated by outliers.\n"
    "robust uses median/IQR; rank is fully non-parametric.":
        "z-score：讓每個指標處於同等地位（建議）。\n"
        "min-max：重現 v1.2 的正規化方式，但容易受離群值主導。\n"
        "robust：使用中位數／四分位距；rank：完全無母數。",
    "Scaling": "縮放方式",
    "Missing values": "缺失值",
    "Drop the later of any pair of metrics more correlated than this. 1.00 disables "
    "the pruning.": "兩個指標的相關高於此值時，剔除後者。1.00 表示不剔除。",
    "Prune |r| above": "剔除 |r| 高於",
    "Clip each metric to this quantile at both tails; 0 disables clipping.":
        "將每個指標的兩端截斷至此分位數；0 表示不截斷。",
    "Winsorise tails": "尾端縮尾（winsorize）",
    "Drop constant metrics": "移除常數指標",
    "Descriptive statistics (original units)": "描述性統計（原始單位）",
    "{n} feature(s) selected": "已選擇 {n} 個特徵",
    "Select at least two features.": "請至少選擇兩個特徵。",

    # ======================================================================
    # 4. Analysis
    # ======================================================================
    "4. Analysis": "4. 分析",
    "Pick what you are trying to find out. Everything below has a sensible default; "
    "open a section only if you want to change it.":
        "選擇你想回答的問題。下方所有項目都已有合理的預設值；只有需要修改時才展開該區塊。",
    "What do you want to find out?": "你想了解什麼？",
    "Which projections to run": "要執行哪些投影",
    "These use the group labels to build the axes, so they separate the groups "
    "whatever the data says — they would separate random noise too. They are "
    "drawn out-of-fold as well, and that panel is the one to believe.":
        "這些方法利用組別標籤建立座標軸，因此無論資料如何都會把組別分開——連隨機雜訊也會"
        "被分開。它們也會以折外（out-of-fold）方式繪製，應以該圖為準。",
    "I understand supervised projections separate groups by construction":
        "我了解監督式投影在建構上就會把組別分開",
    "not installed": "未安裝",
    "not included in the Windows executable": "Windows 執行檔未包含此方法",

    # PyTorch, downloaded on request by the full executable
    "needs PyTorch": "需要 PyTorch",
    "Download PyTorch...": "下載 PyTorch...",
    "PyTorch is downloaded once, in the build that suits this computer: with GPU "
    "support for a suitable NVIDIA card, otherwise the much smaller CPU build. You "
    "are asked before anything is downloaded.":
        "PyTorch 只需下載一次，並會選擇適合這台電腦的版本：有合適的 NVIDIA 顯示卡時"
        "下載 GPU 版，否則下載小得多的 CPU 版。下載前會先詢問你。",
    "{method} needs PyTorch, which is downloaded the first time it is wanted: "
    "press 'Download PyTorch...' beside {method} on the Analysis page, or run "
    "'SOMTrack.exe install-torch'.":
        "{method} 需要 PyTorch，第一次使用時才會下載：請按「分析」頁面中 {method} "
        "旁的「下載 PyTorch...」，或執行「SOMTrack.exe install-torch」。",
    "Looking for the right PyTorch build...": "正在尋找合適的 PyTorch 版本...",
    "with GPU support (CUDA {cuda})": "GPU 版（CUDA {cuda}）",
    "for the CPU": "CPU 版",
    "SLISEMAP needs PyTorch. It is downloaded once and kept in\n{path}\n\n"
    "{reason}.\n\nDownload PyTorch {version} {kind}, {size}?":
        "SLISEMAP 需要 PyTorch。它只需下載一次，並存放在\n{path}\n\n"
        "{reason}。\n\n要下載 PyTorch {version} {kind}嗎？大小約 {size}。",
    "Download PyTorch": "下載 PyTorch",
    "Downloading PyTorch...": "正在下載 PyTorch...",
    "Downloading PyTorch {version} from download.pytorch.org":
        "正在從 download.pytorch.org 下載 PyTorch {version}",
    "the CPU": "CPU",
    "PyTorch {version} is ready and runs on {device}. SLISEMAP can now be ticked.":
        "PyTorch {version} 已就緒，在 {device} 上執行。現在可以勾選 SLISEMAP 了。",
    "Downloading PyTorch ({done} of {total})": "正在下載 PyTorch（{done}／{total}）",
    "Unpacking PyTorch": "正在解壓縮 PyTorch",
    "Checking PyTorch": "正在檢查 PyTorch",
    "PyTorch is ready": "PyTorch 已就緒",
    "The PyTorch download was damaged (its checksum does not match). Please try "
    "again.": "下載的 PyTorch 檔案已損毀（檢查碼不符）。請再試一次。",
    "Not enough free disk space for PyTorch: about {need} is needed on the drive "
    "holding {path}.":
        "磁碟空間不足，無法安裝 PyTorch：{path} 所在的磁碟需要約 {need} 的可用空間。",
    "The GPU build of PyTorch could not use the GPU ({error}); the CPU build is "
    "used instead.": "GPU 版 PyTorch 無法使用 GPU（{error}），改用 CPU 版。",
    "PyTorch was downloaded but does not start: {error}":
        "PyTorch 已下載，但無法啟動：{error}",
    "PyTorch could not be found on download.pytorch.org ({error}). Check the "
    "internet connection and try again.":
        "在 download.pytorch.org 上找不到 PyTorch（{error}）。請檢查網路連線後再試一次。",
    "the CPU build was asked for": "已指定使用 CPU 版",
    "{channel} has no PyTorch for Python {python}":
        "{channel} 頻道沒有 Python {python} 用的 PyTorch",
    "{why}, but no GPU build of PyTorch exists for this Python, so the CPU build":
        "{why}，但沒有適用於此 Python 版本的 GPU 版 PyTorch，因此使用 CPU 版",
    "no NVIDIA GPU was found": "沒有找到 NVIDIA 顯示卡",
    "{name} was found but the driver's CUDA version could not be read":
        "找到 {name}，但讀不到驅動程式支援的 CUDA 版本",
    "{name}, driver supports CUDA {cuda}": "{name}，驅動程式支援 CUDA {cuda}",
    "{name} is a Blackwell card and needs CUDA {needs} or newer, but the driver "
    "only supports {have} -- updating the NVIDIA driver would enable GPU support":
        "{name} 是 Blackwell 架構的顯示卡，需要 CUDA {needs} 以上，但驅動程式只支援 "
        "{have}——更新 NVIDIA 驅動程式即可啟用 GPU 支援",
    "{name} needs CUDA {needs} or newer, but the driver only supports {have} -- "
    "updating the NVIDIA driver would enable GPU support":
        "{name} 需要 CUDA {needs} 以上，但驅動程式只支援 {have}——"
        "更新 NVIDIA 驅動程式即可啟用 GPU 支援",
    "{name}, but no matching PyTorch build is published":
        "找到 {name}，但沒有對應的 PyTorch 版本",
    "{method} is not included in the Windows executable; install SOMTrack with "
    "install.bat to use it.":
        "Windows 執行檔未包含 {method}；若要使用，請以 install.bat 安裝 SOMTrack。",
    "How to test whether the groups differ": "如何檢定組別是否有差異",
    "Self-organising map": "自組織映射圖（SOM）",
    "Behavioural clusters on the map": "映射圖上的行為群集",
    "Run analysis": "執行分析",
    "Test whether the groups differ, and by how much": "檢定組別是否不同，以及差異多大",
    "PERMANOVA and PERMDISP on the sample distances, the energy test, and "
    "cross-validated group assignment with a permutation null.":
        "以樣本間距離進行 PERMANOVA 與 PERMDISP、能量檢定，"
        "以及對照置換虛無分布的交叉驗證組別判別。",
    "each sample is independent": "每個樣本彼此獨立",
    "average within each replicate first": "先在每個重複內取平均",
    "If several samples came from one dish, clutch or imaging session, they are not "
    "independent measurements. SOMTrack detects the replicate structure and blocks "
    "the permutations and the cross-validation folds by it either way; this setting "
    "decides whether to go further and average within each replicate, which is the "
    "most conservative option.":
        "若多個樣本來自同一培養皿、同一窩或同一次影像擷取，它們就不是獨立的測量。"
        "SOMTrack 會偵測重複結構，並據此限制置換與交叉驗證的分折；"
        "此設定決定是否更進一步先在每個重複內取平均——這是最保守的做法。",
    "Experimental unit": "實驗單位",
    "Used by PERMANOVA, PERMDISP and the MDS projection, so the picture and the "
    "test describe the same thing.":
        "PERMANOVA、PERMDISP 與 MDS 投影都使用此距離，讓圖與檢定描述的是同一件事。",
    "Distance between samples": "樣本間距離",
    "linear discriminant (regularised)": "線性判別（正則化）",
    "linear support vector machine": "線性支持向量機",
    "logistic regression": "邏輯斯迴歸",
    "random forest": "隨機森林",
    "Assignment model": "判別模型",
    "How many times the group labels are shuffled to work out what this analysis "
    "achieves when there is nothing to find. 999 supports a smallest p value of "
    "0.001; fewer is faster and less precise.":
        "打亂組別標籤的次數，用以估計在沒有真實差異時此分析會得到的結果。"
        "999 次可支援最小 0.001 的 p 值；次數越少越快，但越不精確。",
    "Label shuffles": "標籤置換次數",
    "Significance is judged by shuffling the labels, not by a binomial test on the "
    "cross-validated accuracy — that test is anti-conservative and reports "
    "differences that are not there.":
        "顯著性是以打亂標籤的置換檢定判斷，而不是對交叉驗證準確率做二項檢定——"
        "後者過於寬鬆，會報告出並不存在的差異。",
    "Algorithm": "演算法",
    "batch      -- fast, deterministic, the standard choice.\n"
    "supervised -- XY-fused SOM; pulls the map towards separating your groups, and "
    "so cannot be used as evidence that they differ.\n"
    "relevance  -- learns a weight per metric (GRLVQ) so uninformative metrics stop "
    "diluting the distance.\n"
    "online     -- the sequential rule the ImageJ macro used.\n"
    "growing    -- grows the map where quantisation error is high.":
        "batch（批次）——快速、結果固定，是標準選擇。\n"
        "supervised（監督式）——XY 融合 SOM；會把映射圖拉向區分你的組別，"
        "因此不能作為組別有差異的證據。\n"
        "relevance（相關性學習）——為每個指標學習權重（GRLVQ），"
        "避免無資訊的指標稀釋距離。\n"
        "online（線上逐筆）——ImageJ 巨集所用的逐筆更新規則。\n"
        "growing（成長型）——在量化誤差高的區域擴增節點。",
    "Choose the map size automatically (5*sqrt(N))": "自動決定映射圖大小（5*sqrt(N)）",
    "Map size": "映射圖大小",
    "Lattice": "網格",
    "Toroidal boundary (removes edge effects)": "環面邊界（消除邊緣效應）",
    "Training epochs": "訓練週期（epoch）",
    "PCA initialisation is deterministic and converges faster than the random start "
    "used in v1.2.": "PCA 初始化結果固定，且比 v1.2 使用的隨機起始收斂更快。",
    "Initialisation": "初始化",
    "Learning rate": "學習率",
    "Neighbourhood time constant": "鄰域時間常數",
    "Supervised SOM only. 0 ignores the labels entirely (= batch SOM); high values "
    "force separation and overstate it. Report whatever you used; 0.2-0.4 is a "
    "defensible range.":
        "僅用於監督式 SOM。0 表示完全忽略標籤（等同批次 SOM）；數值高會強迫分離並誇大差異。"
        "請報告你所使用的值；0.2–0.4 是站得住腳的範圍。",
    "Label weight (supervised)": "標籤權重（監督式）",
    "Spread factor (growing)": "擴展係數（成長型）",
    "Snapshot interval": "快照間隔",
    "Random seed": "亂數種子",
    "Divide the map into behavioural clusters": "將映射圖劃分為行為群集",
    "Method": "方法",
    "to": "至",
    "Try cluster counts": "嘗試的群集數",
    "Weight nodes by their sample count": "依樣本數為節點加權",
    "Stops empty codebook vectors, which the SOM only dragged along behind their "
    "neighbours, from defining a cluster.":
        "避免那些只是被鄰近節點拖著走的空碼簿向量自成一個群集。",
    "The best count is chosen by the average rank of the silhouette, Davies-Bouldin "
    "and Calinski-Harabasz indices; every count in the range is still saved.":
        "最佳群集數依輪廓係數、Davies-Bouldin 與 Calinski-Harabasz 指數的平均排名選出；"
        "範圍內每個群集數的結果仍會全部保存。",
    "{n} projection": "{n} 個投影",
    "{n} projections": "{n} 個投影",
    "{n} label shuffles": "{n} 次標籤置換",
    "will run: {plan}": "將執行：{plan}",
    "This map is trained with the group labels, so it separates the groups by "
    "construction. Report the label weight, and take the evidence from the "
    "cross-validated statistics rather than from the map.":
        "此映射圖在訓練時使用了組別標籤，因此在建構上就會把組別分開。"
        "請報告標籤權重，並以交叉驗證的統計結果（而非映射圖）作為證據。",

    # ======================================================================
    # 5. Results
    # ======================================================================
    "5. Results": "5. 結果",
    "The conclusion is generated from the numbers, so it cannot disagree with the "
    "tables behind it. Every figure carries its own caption; use the toolbar above a "
    "figure to pan, zoom or save it.":
        "結論由數值自動產生，因此不會與背後的表格相矛盾。每張圖都附有圖說；"
        "可用圖上方的工具列平移、縮放或儲存。",
    "What this analysis found, and what it does not say.": "本分析的發現，以及它沒有說明的事。",
    "Conclusion": "結論",
    "Multivariate tests. PERMANOVA asks whether the group averages differ; PERMDISP "
    "asks the separate question of whether the groups differ in spread. A "
    "significant PERMANOVA with a significant PERMDISP may mean 'more variable', not "
    "'different'.":
        "多變量檢定。PERMANOVA 檢驗各組平均是否不同；PERMDISP 則另外檢驗各組的離散程度"
        "是否不同。PERMANOVA 與 PERMDISP 同時顯著時，可能代表「變異較大」，而非「不同」。",
    "Group difference": "組別差異",
    "Which metrics carry the difference. Read the activation column, not the "
    "weight: a large weight can belong to a metric that carries no group "
    "information and only cancels noise in another.":
        "哪些指標承載了差異。請看活化模式（activation）欄，而不是權重：權重大的指標"
        "可能本身不含任何組別資訊，只是用來抵銷另一個指標中的雜訊。",
    "Key metrics": "關鍵指標",
    "How much of each projection can be believed. Higher R_NX area preserves more "
    "neighbourhoods; a high unreliable fraction means that picture should be read "
    "for broad structure only.":
        "每個投影可信的程度。R_NX 曲線下面積越高，保留的鄰域越多；"
        "不可靠點比例高，表示該圖只適合用來看大致結構。",
    "Projection quality": "投影品質",
    "Map quality and clustering diagnostics": "映射圖品質與分群診斷",
    "Map quality": "映射圖品質",
    "Per-metric association with the experimental group, sorted by effect size":
        "各指標與實驗組別的關聯，依效應量排序",
    "Metric statistics": "指標統計",
    "Which node each sample landed on": "每個樣本落在哪個節點",
    "Assignments": "樣本歸屬",
    "The statistics layer was switched off, so there is no conclusion to report. "
    "Turn it on under <i>How to test whether the groups differ</i> and run again.":
        "統計分析已關閉，因此沒有結論可以報告。請在<i>如何檢定組別是否有差異</i>中開啟，"
        "然後重新執行。",
    "Separates:": "可區分：",
    "Does not separate:": "無法區分：",
    "Main contributing metrics:": "主要貢獻指標：",
    "Limits of this analysis": "本分析的限制",
    "The full report, including the methods paragraph and the reference list for "
    "every algorithm this run used, is written to RESULTS_REPORT.html and "
    "methods.txt when you export -- in English, followed by a complete Chinese "
    "translation.":
        "完整報告（包括方法段落，以及本次執行所用每個演算法的參考文獻）會在匯出時寫入 "
        "RESULTS_REPORT.html 與 methods.txt——先是英文版，其後附上完整的中文翻譯。",

    # ======================================================================
    # 6. Compare
    # ======================================================================
    "6. Compare": "6. 比較",
    "Structure that survives several projections is a property of your data. "
    "Structure that appears in only one is a property of that algorithm.":
        "在多種投影中都存在的結構，是你資料本身的特性；只出現在單一投影中的結構，"
        "則是該演算法的特性。",
    "Each panel is the same samples under a different projection, with the area "
    "under its R_NX curve and the share of points it placed unreliably.":
        "每個面板都是同一批樣本在不同投影下的呈現，並標出其 R_NX 曲線下面積，"
        "以及被放置得不可靠的點所佔比例。",
    "Methods side by side": "方法並列比較",
    "Higher R_NX area preserves more neighbourhoods. A supervised method will look "
    "good here for the wrong reason — it was given the labels.":
        "R_NX 曲線下面積越高，保留的鄰域越多。監督式方法在這裡會因錯誤的理由而看起來"
        "表現很好——因為它事先拿到了標籤。",
    "Quality table": "品質表",
    "Parameter scan": "參數掃描",
    "Run one method across a range of settings and see whether the answer changes. "
    "A wide plateau is the useful result: it means the setting does not matter for "
    "your data, which is worth reporting.":
        "在一系列設定下執行同一種方法，觀察結果是否改變。寬廣的高原區（plateau）"
        "才是有用的結果：它表示此設定對你的資料影響不大，值得在報告中說明。",
    "Scan": "掃描",
    "scored by": "評分依據",
    "'Unreliably placed points' is the criterion of Xia, Lee & Li (2024): it turns "
    "'what perplexity should I use' into a question with an answer. Scoring by how "
    "well the known groups separate is a supervised choice, and the report says so.":
        "「放置不可靠的點」是 Xia、Lee & Li（2024）提出的準則：它讓「該用多少 "
        "perplexity」成為一個有答案的問題。若以已知組別分開的程度評分，則屬於監督式的"
        "選擇，報告中也會如此註明。",
    "Run scan": "執行掃描",
    "Use these settings for the next run": "下次執行時使用這些設定",
    "Pins the chosen values as explicit overrides. They will appear in the methods "
    "section as a choice you made.":
        "將選定的數值固定為明確的覆寫設定，並會在方法段落中記載為你所做的選擇。",
    "  (not in the last run)": "  （上次執行未包含）",
    "Comparison figure '{name}' skipped: {error}": "已略過比較圖「{name}」：{error}",
    "Scan figure '{name}' skipped: {error}": "已略過掃描圖「{name}」：{error}",
    "{method} will use {settings} on the next run, and the methods section will "
    "record it as your choice.":
        "{method} 將在下次執行時使用 {settings}，方法段落也會將其記載為你的選擇。",

    # ======================================================================
    # 7. Export
    # ======================================================================
    "7. Export": "7. 匯出",
    "PDF and SVG keep every label as editable text, so figures can be restyled in "
    "Illustrator or Inkscape without re-running the analysis.":
        "PDF 與 SVG 會將所有標籤保留為可編輯文字，因此不必重新分析，"
        "就能在 Illustrator 或 Inkscape 中調整圖表樣式。",
    "Output folder": "輸出資料夾",
    "Formats": "格式",
    "PNG (raster, 600 dpi)": "PNG（點陣圖，600 dpi）",
    "PDF (vector, editable text)": "PDF（向量圖，可編輯文字）",
    "SVG (vector, editable text)": "SVG（向量圖，可編輯文字）",
    "MP4 training animation": "MP4 訓練過程動畫",
    "CSV tables + one .xlsx workbook": "CSV 表格 + 一個 .xlsx 活頁簿",
    "ffmpeg was not found on PATH; the animation will fall back to an animated GIF.":
        "在 PATH 中找不到 ffmpeg；動畫將改以 GIF 格式輸出。",
    "Report language": "報告語言",
    "Add a Traditional Chinese translation after the English report":
        "在英文報告之後附上繁體中文翻譯",
    "RESULTS_REPORT.html, RESULTS_REPORT.md and methods.txt are written in English "
    "first; the translation follows as a second, complete version. Text inside the "
    "figures and the contents of the tables stay in English, so every value can be "
    "matched between the two.":
        "RESULTS_REPORT.html、RESULTS_REPORT.md 與 methods.txt 會先以英文撰寫，"
        "翻譯則作為第二份完整版本附於其後。圖中的文字與表格內容維持英文，"
        "方便兩個版本之間逐一對照每個數值。",
    "Figure style": "圖表樣式",
    "180 mm is a typical double-column width; 90 mm single.":
        "180 mm 為常見的雙欄寬度；單欄為 90 mm。",
    "Figure width (mm)": "圖寬（mm）",
    "Base font size (pt)": "基本字級（pt）",
    "Font family": "字型",
    "PNG resolution (dpi)": "PNG 解析度（dpi）",
    "'somtrack' is the Okabe-Ito colour-blind-safe set; 'legacy_hsb' reproduces the "
    "v1.2 hue wheel.":
        "「somtrack」是對色盲友善的 Okabe-Ito 配色；「legacy_hsb」重現 v1.2 的色相環。",
    "Group palette": "組別配色",
    "Draw a figure legend under every panel": "在每個面板下方加上圖說",
    "Per-group map transparency": "各組映射圖透明度",
    " % opaque": " % 不透明",
    "0 samples": "0 個樣本",
    "1 sample": "1 個樣本",
    "2 samples": "2 個樣本",
    ">= 3 samples": "≥ 3 個樣本",
    "100 % opaque (fixed)": "100 % 不透明（固定）",
    "Export everything": "全部匯出",
    "Open output folder": "開啟輸出資料夾",

    # ======================================================================
    # Recipes
    # ======================================================================
    "Explore the data": "探索資料",
    "Map the data, see how it is arranged, and check whether the groups differ.":
        "將資料繪成映射圖、觀察其分布方式，並檢查組別之間是否有差異。",
    "Batch SOM, the installed unsupervised projections, and the full statistics "
    "layer. The safe default if you are not sure.":
        "批次 SOM、已安裝的非監督式投影，以及完整的統計分析。不確定時最安全的預設選擇。",
    "Test whether my groups differ": "檢定我的組別是否不同",
    "Answer 'can these treatments be told apart' with a number and a p value, not an "
    "impression.": "用數字與 p 值、而非印象，回答「這些處理能否被區分」。",
    "PERMANOVA and PERMDISP on the distances the pictures are drawn from, the energy "
    "test, and cross-validated classification with a permutation null. Supervised "
    "projections stay off, because they separate groups by construction and would "
    "beg the question.":
        "以繪圖所用的同一種距離進行 PERMANOVA 與 PERMDISP、能量檢定，以及對照置換虛無"
        "分布的交叉驗證分類。監督式投影保持關閉，因為它們在建構上就會分開組別，"
        "等於先假設了結論。",
    "Find which measurements matter": "找出重要的測量指標",
    "Rank the metrics that carry the difference, and say how much each one is worth.":
        "為承載差異的指標排序，並說明每個指標的貢獻有多大。",
    "Relevance-learning SOM, a linear SVM with Haufe-transformed activation "
    "patterns, permutation importance per metric and per correlated cluster, and "
    "effect sizes in the original units.":
        "相關性學習 SOM、經 Haufe 轉換為活化模式的線性 SVM、以單一指標與相關指標群計算的"
        "置換重要性，以及原始單位的效應量。",
    "Check that the picture is real": "確認圖中的結構是真的",
    "Run several projections and several random seeds, and report only what "
    "survives all of them.": "執行多種投影與多個亂數種子，只報告在所有情況下都存在的結構。",
    "Six projections, per-point reliability against a scrambled null, seed "
    "stability by Procrustes alignment, and the agreement matrix between methods.":
        "六種投影、對照打亂虛無分布的逐點可靠度、以 Procrustes 對齊評估的亂數種子穩定性，"
        "以及方法之間的一致性矩陣。",
    "Look for a dose or time gradient": "尋找劑量或時間梯度",
    "For treatments that form a series rather than separate classes.":
        "適用於構成連續序列、而非彼此分離類別的處理。",
    "Adds PHATE, which is built for continuous trajectories, next to PCA and MDS so "
    "a gradient is not forced into clusters.":
        "在 PCA 與 MDS 之外加入專為連續軌跡設計的 PHATE，避免把梯度硬是切成群集。",
    "Reproduce the v1.2 macro": "重現 v1.2 巨集",
    "The original ImageJ workflow, for comparison with old results.":
        "原始的 ImageJ 流程，用於與舊結果比較。",
    "Sequential SOM with random initialisation, the legacy hue wheel, PCA only, and "
    "the statistics layer switched off. Read AUDIT.md before comparing numbers: "
    "several v1.2 statistics were wrong.":
        "隨機初始化的逐筆 SOM、舊版色相環、僅 PCA，並關閉統計分析。比較數值前請先閱讀 "
        "AUDIT.md：v1.2 有數項統計量是錯誤的。",

    # ======================================================================
    # Projection registry
    # ======================================================================
    "Linear projections": "線性投影",
    "Non-linear projections": "非線性投影",
    "Supervised projections": "監督式投影",
    "PCA": "主成分分析（PCA）",
    "MDS / PCoA": "多元尺度分析（MDS／PCoA）",
    "t-SNE": "t-SNE",
    "UMAP": "UMAP",
    "densMAP": "densMAP",
    "PaCMAP": "PaCMAP",
    "PHATE": "PHATE",
    "Isomap": "Isomap",
    "Kernel PCA": "核主成分分析（Kernel PCA）",
    "LDA": "線性判別分析（LDA）",
    "PLS-DA": "PLS-DA",
    "Linear SVM": "線性 SVM",
    "Supervised UMAP": "監督式 UMAP",
    "SLISEMAP": "SLISEMAP",
    # summaries (the method picker)
    "Linear, deterministic, directly interpretable. Start here.":
        "線性、結果固定、可直接解讀。建議從這裡開始。",
    "The only projection whose distances are the ones the statistics test.":
        "唯一一種所用距離與統計檢定完全相同的投影。",
    "Sharpens local neighbourhoods. Cluster sizes and gaps mean nothing.":
        "強化局部鄰域。群集的大小與間距沒有意義。",
    "Between PCA and t-SNE: keeps some global shape, sharpens local detail.":
        "介於 PCA 與 t-SNE 之間：保留部分整體形狀，同時強化局部細節。",
    "UMAP that also preserves how tightly packed each region is, so 'this group is "
    "more variable' stays visible.":
        "同時保留各區域密集程度的 UMAP，讓「這組變異較大」仍然看得出來。",
    "Balances local detail and overall shape better than t-SNE or UMAP, and barely "
    "needs tuning.": "在局部細節與整體形狀之間取得比 t-SNE 或 UMAP 更好的平衡，幾乎不需調參。",
    "Best when the biology is a gradient (dose, time, development) rather than "
    "separate clusters.": "最適合生物現象呈梯度（劑量、時間、發育）而非分離群集的情況。",
    "Preserves distances measured along the data's own surface.":
        "保留沿著資料本身曲面量測的距離。",
    "PCA after a non-linear transform; picks up curved structure.":
        "經非線性轉換後再做 PCA；能捕捉彎曲的結構。",
    "The classical 'can these groups be told apart' projection, regularised for "
    "small samples.": "經典的「這些組別能否區分」投影，並針對小樣本做了正則化。",
    "The standard discriminant projection in metabolomics. Its score plot means "
    "nothing without the cross-validated number beside it.":
        "代謝體學中標準的判別投影。若旁邊沒有交叉驗證的數值，其得分圖毫無意義。",
    "Finds the widest gap between groups. Its weights need the Haufe transform "
    "before they can be read as 'this metric matters'.":
        "找出組別之間最寬的間隔。其權重須經 Haufe 轉換後，才能解讀為「這個指標很重要」。",
    "UMAP pulled towards the labels. Useful for showing a structure you have already "
    "demonstrated; never for demonstrating one.":
        "被拉向標籤的 UMAP。可用於展示已證實的結構，但絕不能用來證明結構存在。",
    "Places samples by which metrics explain them, so you can see whether a "
    "treatment acts the same way on every individual.":
        "依照「由哪些指標解釋」來擺放樣本，讓你看出某個處理是否對每個個體都有相同作用。",
    # details (the methods paragraph)
    "principal component analysis on the scaled feature matrix, with component "
    "loadings reported in correlation units":
        "對縮放後的特徵矩陣進行主成分分析，成分負荷量以相關係數單位報告",
    "multidimensional scaling of the sample distance matrix, using the same distance "
    "as the multivariate tests":
        "對樣本距離矩陣進行多元尺度分析，使用與多變量檢定相同的距離",
    "t-distributed stochastic neighbour embedding": "t 分布隨機鄰域嵌入",
    "uniform manifold approximation and projection": "均勻流形近似與投影",
    "density-preserving UMAP, which keeps relative local density so that differences "
    "in within-group spread survive the projection":
        "保留密度的 UMAP，會維持相對的局部密度，使組內離散程度的差異在投影後仍然保留",
    "pairwise-controlled manifold approximation, which balances near-neighbour, "
    "mid-near and far pairs explicitly":
        "成對控制的流形近似，明確平衡近鄰、中近與遠距樣本對",
    "PHATE diffusion-based embedding": "基於擴散的 PHATE 嵌入",
    "Isomap geodesic multidimensional scaling": "Isomap 測地多元尺度分析",
    "kernel principal component analysis": "核主成分分析",
    "linear discriminant analysis with Ledoit-Wolf shrinkage, drawn both in-sample "
    "and out-of-fold":
        "採 Ledoit-Wolf 收縮的線性判別分析，同時繪製樣本內與折外結果",
    "partial least squares discriminant analysis": "偏最小平方判別分析",
    "a linear support vector machine, with weights converted to activation patterns "
    "before interpretation": "線性支持向量機，其權重在解讀前先轉換為活化模式",
    "supervised UMAP with the group label as the target variable":
        "以組別標籤為目標變數的監督式 UMAP",
    "SLISEMAP supervised manifold visualisation, which places each sample by the "
    "local linear model that explains it":
        "SLISEMAP 監督式流形視覺化，依解釋每個樣本的局部線性模型來擺放樣本",
    # caveats (printed on the figures' report entries and in the methods caveats)
    "Distances between well-separated clusters are not meaningful; only local "
    "neighbourhoods are.": "明顯分離的群集之間的距離沒有意義；只有局部鄰域才有意義。",
    "Designed for continuous gradients; clusters may be drawn as branches.":
        "為連續梯度而設計；群集可能被畫成分支。",
    "Assumes the data lie on one connected surface; disconnected groups are joined "
    "by the shortest available path.":
        "假設資料位於單一連通曲面上；彼此不相連的組別會以最短可用路徑連接。",
    "Axes are combinations in a transformed space and are not directly interpretable "
    "as metric loadings.": "座標軸是轉換空間中的組合，無法直接解讀為指標負荷量。",
    "Supervised projection: the group labels were used to build these axes, so the "
    "groups separate here by construction and would separate on random data too. "
    "Judge separation from the cross-validated score, not from the picture.":
        "監督式投影：這些座標軸是用組別標籤建立的，因此組別在此處的分離是建構使然，"
        "即使是隨機資料也會分開。請以交叉驗證分數、而非圖形來判斷分離程度。",
    "Supervised projection: the group labels were used to build these axes, so the "
    "groups separate here by construction and would separate on random data too. "
    "Judge separation from the cross-validated score, not from the picture. This "
    "method in particular is known to separate training data that it cannot "
    "separate on held-out data.":
        "監督式投影：這些座標軸是用組別標籤建立的，因此組別在此處的分離是建構使然，"
        "即使是隨機資料也會分開。請以交叉驗證分數、而非圖形來判斷分離程度。"
        "此方法尤其已知會把訓練資料分開，卻無法分開保留（held-out）資料。",
    "Supervised projection: positions come from local models fitted to the labels, "
    "so proximity here means 'explained the same way', not 'similar measurements', "
    "and the groups will look organised whatever the data says.":
        "監督式投影：位置來自以標籤擬合的局部模型，因此此處的鄰近代表「以相同方式被解釋」，"
        "而非「測量值相似」；無論資料如何，各組看起來都會井然有序。",
    "UMAP needs:  pip install umap-learn": "UMAP 需要安裝：  pip install umap-learn",
    "densMAP needs:  pip install umap-learn": "densMAP 需要安裝：  pip install umap-learn",
    "PaCMAP needs:  pip install pacmap": "PaCMAP 需要安裝：  pip install pacmap",
    "PHATE needs:  pip install phate": "PHATE 需要安裝：  pip install phate",
    "Supervised UMAP needs:  pip install umap-learn":
        "監督式 UMAP 需要安裝：  pip install umap-learn",
    "SLISEMAP needs:  pip install slisemap   (it pulls in PyTorch)":
        "SLISEMAP 需要安裝：  pip install slisemap   （會一併安裝 PyTorch）",
    # parameters
    "Distance": "距離",
    "Perplexity": "困惑度（perplexity）",
    "Iterations": "迭代次數",
    "Starting layout": "起始配置",
    "Neighbours": "鄰居數",
    "Minimum separation": "最小間距",
    "Mid-near weight": "中近樣本對權重",
    "Far-pair weight": "遠距樣本對權重",
    "Kernel decay": "核衰減",
    "Kernel": "核函數",
    "Kernel width": "核寬度",
    "Label permutations": "標籤置換次數",
    "Components": "成分數",
    "Regularisation": "正則化",
    "Label influence": "標籤影響力",
    "Embedding radius": "嵌入半徑",
    "Sparsity": "稀疏度",
    "How distance between two samples is measured. Keep this the same as the "
    "statistics setting so the picture and the test describe the same thing.":
        "兩個樣本之間距離的計算方式。請與統計設定保持一致，讓圖與檢定描述同一件事。",
    "Classical scaling is exact and deterministic. SMACOF fits the distances "
    "iteratively and reports a stress value.":
        "古典尺度法精確且結果固定；SMACOF 以迭代方式擬合距離，並報告應力（stress）值。",
    "Roughly how many neighbours each point is pulled towards. Small values show "
    "fine detail, large values show broad structure. It must stay below (n-1)/3.":
        "大約是每個點被拉向多少個鄰居。數值小呈現細節，數值大呈現整體結構。"
        "必須小於 (n-1)/3。",
    "More iterations settle the layout; 1000 is almost always enough.":
        "迭代次數越多，配置越穩定；1000 次幾乎都已足夠。",
    "Starting from PCA makes the result reproducible and keeps more of the global "
    "arrangement.": "從 PCA 開始可使結果可重現，並保留更多整體排列。",
    "How much of the data each point looks at. Small values show local detail, "
    "large values show the overall shape.":
        "每個點參考多少資料。數值小呈現局部細節，數值大呈現整體形狀。",
    "How tightly points may be packed. Larger values spread clusters out and make "
    "them easier to read.": "點可以擠得多緊密。數值越大，群集越分散、越容易判讀。",
    "How distance between two samples is measured.": "兩個樣本之間距離的計算方式。",
    "10 works for almost any data set below ten thousand samples; this is the "
    "parameter PaCMAP is least sensitive to.":
        "對樣本數少於一萬的資料集，10 幾乎都適用；這是 PaCMAP 最不敏感的參數。",
    "Higher values pull the overall arrangement together.": "數值越高，整體排列越聚攏。",
    "Higher values push unrelated points further apart.": "數值越高，無關的點被推得越遠。",
    "How far the diffusion step reaches.": "擴散步驟所能觸及的範圍。",
    "How quickly influence falls off with distance.": "影響力隨距離衰減的速度。",
    "How many neighbours define the surface. Too few breaks it into pieces; too many "
    "short-circuits it.": "用多少鄰居定義曲面。太少會使曲面破碎；太多則會造成捷徑。",
    "Which kind of curvature to allow.": "允許何種曲率。",
    "0 lets scikit-learn choose (1 / number of metrics).":
        "0 表示由 scikit-learn 自動選擇（1／指標數）。",
    "How many times the group labels are shuffled to work out what this projection "
    "would achieve by chance.": "打亂組別標籤的次數，用以估計此投影在純屬機遇時會得到的結果。",
    "How many latent directions to fit. More components fit the training data better "
    "and generalise worse.": "要擬合多少個潛在方向。成分越多，越貼合訓練資料，但泛化能力越差。",
    "How many times the labels are shuffled to build the null.":
        "為建立虛無分布而打亂標籤的次數。",
    "Small values keep the boundary simple and are the safer choice when there are "
    "few samples.": "數值小會使邊界保持簡單，在樣本少時是較安全的選擇。",
    "0 ignores the labels entirely (ordinary UMAP); 1 lets them dominate. Report "
    "whatever you used.": "0 表示完全忽略標籤（即一般的 UMAP）；1 表示讓標籤主導。"
                          "請報告你所使用的值。",
    "How spread out the layout is. Larger values separate the local models more "
    "sharply.": "配置的展開程度。數值越大，各局部模型分得越清楚。",
    "Higher values force each local model to use fewer metrics, which makes the "
    "explanations easier to read.": "數值越高，每個局部模型使用的指標越少，解釋也越容易閱讀。",
    "{method} is not installed.": "{method} 尚未安裝。",
    "{method} needs at least two labelled groups.": "{method} 至少需要兩個有標籤的組別。",
    "{method} needs at least {n} samples (this data set has {have}).":
        "{method} 至少需要 {n} 個樣本（此資料集有 {have} 個）。",
    "{method} failed and was skipped: {error}": "{method} 執行失敗，已略過：{error}",

    # ======================================================================
    # Parameter scan
    # ======================================================================
    "neighbourhood preservation across all scales": "各尺度下的鄰域保留程度",
    "fraction of points the projection places unreliably": "投影中被放置得不可靠的點所佔比例",
    "absence of invented neighbours": "不產生虛假鄰居的程度",
    "how cleanly the known groups sit apart in the projection":
        "已知組別在投影中分開的清晰程度",
    "The best setting was {best}; no other setting came within {tol:.0%} of it.":
        "最佳設定為 {best}；其他設定都未達到其 {tol:.0%} 範圍內。",
    "{param} from {lo} to {hi}": "{param} 從 {lo} 到 {hi}",
    "{n} of {total} settings scored within {tol:.0%} of the best ({ranges}), so the "
    "result does not depend on the exact choice. {best} was used.":
        "{total} 組設定中有 {n} 組的分數落在最佳值的 {tol:.0%} 範圍內（{ranges}），"
        "因此結果不取決於確切的選擇。本次採用 {best}。",
    "Settings were scored by {criterion}.": "各設定依{criterion}評分。",
    "Settings were scored by quantisation error.": "各設定依量化誤差評分。",
    "{method} parameter scan": "{method} 參數掃描",
    "{n} settings scored by {criterion}": "共 {n} 組設定，依{criterion}評分",
    "SOM parameter scan": "SOM 參數掃描",
    "{n} settings compared by map quality": "共 {n} 組設定，依映射圖品質比較",

    # ======================================================================
    # Progress, warnings and notes written during a run
    # ======================================================================
    "Computing metrics ({i}/{n} tracks)": "計算指標中（{i}/{n} 條軌跡）",
    "Preparing feature matrix": "準備特徵矩陣",
    "'{algorithm}' SOM needs >= 2 groups; falling back to batch SOM.":
        "「{algorithm}」SOM 需要至少 2 個組別；改用批次 SOM。",
    "Training SOM": "訓練 SOM",
    "Training SOM (epoch {i}/{n})": "訓練 SOM（第 {i}/{n} 個訓練週期）",
    "Clustering nodes": "節點分群",
    "Running projections": "執行投影",
    "Projections ({i}/{n})": "投影（{i}/{n}）",
    "Testing metric-group associations": "檢定指標與組別的關聯",
    "Analysis complete": "分析完成",
    "Testing whether the groups differ": "檢定組別是否有差異",
    "Cross-validating group assignment": "交叉驗證組別判別",
    "Measuring which metrics matter": "評估哪些指標重要",
    "Estimating effect sizes": "估計效應量",
    "Rendering {name}": "繪製 {name}",
    "Figures complete": "圖表完成",
    "Writing figures": "寫入圖表",
    "Writing tables": "寫入表格",
    "Rendering animation": "繪製動畫",
    "Writing the report": "撰寫報告",
    "Rendering the colour check": "繪製色覺檢查圖",
    "Supervised projections ({methods}) were requested but are off by default, "
    "because they separate groups by construction. Enable them with "
    "embedding.allow_supervised = True once the cross-validated result is in hand.":
        "已要求執行監督式投影（{methods}），但它們預設為關閉，因為它們在建構上就會分開"
        "組別。取得交叉驗證結果後，可設定 embedding.allow_supervised = True 啟用。",
    "Figure '{name}' skipped: {error}": "已略過圖「{name}」：{error}",
    "Excel workbook not written: {error}": "未寫入 Excel 活頁簿：{error}",
    "Training animation skipped: {error}": "已略過訓練動畫：{error}",
    "Report not written: {error}": "未寫入報告：{error}",
    "Colour check not written: {error}": "未寫入色覺檢查圖：{error}",
    "No features selected.": "未選擇任何特徵。",
    "Dropped {n} all-NaN feature(s).": "已移除 {n} 個全為缺失值（NaN）的特徵。",
    "Dropped {n} sample(s) containing NaN.": "已移除 {n} 個含有缺失值（NaN）的樣本。",
    "Dropped {n} feature(s) containing NaN.": "已移除 {n} 個含有缺失值（NaN）的特徵。",
    "Median-imputed {n} missing value(s).": "已以中位數填補 {n} 個缺失值。",
    "Fewer than 3 samples remain after the NaN policy.": "依缺失值處理原則處理後，剩下的樣本少於 3 個。",
    "Winsorised to the [{lo:.1%}, {hi:.1%}] range.": "已縮尾至 [{lo:.1%}, {hi:.1%}] 範圍。",
    "Dropped {n} constant feature(s).": "已移除 {n} 個常數特徵。",
    "Pruned {n} feature(s) with |r| > {r:.2f}: {names}":
        "已剔除 {n} 個 |r| > {r:.2f} 的特徵：{names}",
    "Applied user feature weights.": "已套用使用者設定的特徵權重。",
    "Fewer than 2 usable features remain.": "可用的特徵少於 2 個。",
    "Supervised SOM needs at least two experimental groups.": "監督式 SOM 至少需要兩個實驗組別。",
    "Relevance SOM needs at least two experimental groups.": "相關性學習 SOM 至少需要兩個實驗組別。",

    # ======================================================================
    # Replicate structure and cross-validation
    # ======================================================================
    "Samples were treated as independent units.": "樣本被視為彼此獨立的單位。",
    "The replicate column held a single value, so samples were treated as "
    "independent units.": "重複欄位只有單一值，因此樣本被視為彼此獨立的單位。",
    "Replicates were nested within groups ({n} replicates, each belonging to one "
    "group), so the replicate was treated as the experimental unit.":
        "重複巢套於組別之內（共 {n} 個重複，每個重複只屬於一個組別），"
        "因此以重複作為實驗單位。",
    "Every replicate contained several groups ({n} blocks), so the design was "
    "treated as randomised blocks and labels were permuted within blocks.":
        "每個重複都包含多個組別（共 {n} 個區集），因此將設計視為隨機區集，"
        "並在各區集內置換標籤。",
    "Replicates were partly nested and partly crossed with the groups ({n} "
    "replicates); labels were permuted within blocks where possible and whole "
    "replicates were kept inside one cross-validation fold.":
        "重複與組別之間部分巢套、部分交叉（共 {n} 個重複）；在可行處於區集內置換標籤，"
        "並將整個重複保留在同一個交叉驗證折內。",
    "leave-one-replicate-out cross-validation": "留一重複（leave-one-replicate-out）交叉驗證",
    "Each fold held out one whole replicate.": "每一折都保留一整個重複作為測試。",
    "{k}-fold cross-validation with whole replicates held out together":
        "整個重複一併保留為測試資料的 {k} 折交叉驗證",
    "No replicate appeared in both the training and the test set, so the score "
    "cannot come from recognising a replicate.":
        "沒有任何重複同時出現在訓練集與測試集中，因此分數不可能來自辨認出某個重複。",
    "{k}-fold grouped cross-validation": "分組 {k} 折交叉驗證",
    "No replicate appeared in both training and test sets.":
        "沒有任何重複同時出現在訓練集與測試集中。",
    "{k}-fold stratified cross-validation": "分層 {k} 折交叉驗證",
    "Folds preserved the group proportions.": "各折保持了組別比例。",
    "{k}-fold stratified cross-validation repeated {repeats} times":
        "重複 {repeats} 次的分層 {k} 折交叉驗證",
    "Folds preserved the group proportions; repeating the split reduces the "
    "influence of any one partition.": "各折保持了組別比例；重複切分可降低任何單一切分方式的影響。",

    # ======================================================================
    # Statistics: tests, classification, verdict
    # ======================================================================
    "euclidean": "歐氏",
    "correlation": "相關",
    "cityblock": "城市街區（曼哈頓）",
    "cosine": "餘弦",
    "hexagonal": "六角形",
    "rectangular": "矩形",
    "At least two groups are needed for a separation test.": "組別分離檢定至少需要兩個組別。",
    "The multivariate test could not be run.": "無法執行多變量檢定。",
    "The groups did not differ detectably in their overall multivariate phenotype.":
        "各組在整體多變量表型上沒有可偵測的差異。",
    "The groups differ, but they also differ in how variable they are, so at least "
    "part of the separation is a difference in spread rather than a shift in the "
    "group average. Read a result like this as 'these animals are more variable', "
    "not 'these animals are faster', unless the per-metric effects say otherwise.":
        "各組之間有差異，但它們的變異程度也不同，因此至少有一部分的分離來自離散程度的差異，"
        "而非組平均的位移。除非各指標的效應另有說明，否則這類結果應解讀為「這些動物變異"
        "較大」，而不是「這些動物游得較快」。",
    "The groups differ in their multivariate average. PERMDISP did not detect a "
    "difference in spread, which supports a shift in the average; it does not show "
    "that the spreads are equal, only that a difference was not detected.":
        "各組的多變量平均不同。PERMDISP 未偵測到離散程度的差異，這支持平均位移的解讀；"
        "但這並不表示離散程度相等，只表示未偵測到差異。",
    "regularised linear discriminant analysis": "正則化線性判別分析",
    "linear discriminant analysis with Ledoit-Wolf shrinkage of the covariance "
    "estimate, which is what keeps it stable when the number of metrics approaches "
    "the number of samples":
        "對共變異數估計採 Ledoit-Wolf 收縮的線性判別分析，"
        "使其在指標數接近樣本數時仍保持穩定",
    "a linear support vector machine with balanced class weights":
        "採平衡類別權重的線性支持向量機",
    "regularised logistic regression": "正則化邏輯斯迴歸",
    "multinomial logistic regression with an L2 penalty": "採 L2 懲罰項的多項邏輯斯迴歸",
    "a random forest with balanced class weights": "採平衡類別權重的隨機森林",
    "Classification could not be run.": "無法執行分類。",
    " [95% CI {lo:.2f}-{hi:.2f}]": " [95% 信賴區間 {lo:.2f}–{hi:.2f}]",
    "permutation p = {p:.3f}": "置換 p = {p:.3f}",
    "no permutation test": "未進行置換檢定",
    "balanced accuracy {ba:.2f}{ci} (chance {chance:.2f}; {p}, {n} permutations)":
        "平衡準確率 {ba:.2f}{ci}（機率水準 {chance:.2f}；{p}，{n} 次置換）",
    "Too few samples per group to cross-validate.": "每組樣本太少，無法進行交叉驗證。",
    "Cross-validation produced no complete out-of-fold pass.":
        "交叉驗證未能產生一次完整的折外預測。",
    "The design allows only {eff} distinct label arrangements, so no p value below "
    "{p:.3g} is attainable.": "此設計只允許 {eff} 種不同的標籤排列，因此 p 值不可能低於 {p:.3g}。",
    "Too few samples per group for permutation importance.": "每組樣本太少，無法計算置換重要性。",
    "Cross-validated classification could not be run: the training folds were too "
    "small for the {model} ({error}). Collect more samples or replicates per group "
    "for this test.":
        "無法進行交叉驗證分類：訓練折的樣本數不足以擬合{model}（{error}）。"
        "此檢定需要每組有更多樣本或重複。",
    "Permutation importance could not be run: the training folds were too small "
    "({error}).":
        "無法計算置換重要性：訓練折的樣本數太少（{error}）。",
    "{stage} could not be run and was skipped: {error}": "{stage}無法執行，已略過：{error}",
    "The tests for a group difference": "組別差異檢定",
    "Cross-validated classification": "交叉驗證分類",
    "Permutation importance": "置換重要性",
    "Effect sizes": "效應量",
    "Averaging within each replicate was requested, but there is no usable "
    "replicate column, so every sample was analysed as its own unit.":
        "已要求先在每個重複內取平均，但沒有可用的重複欄位，因此每個樣本都以獨立單位分析。",
    "Averaging within each replicate was requested, but the replicates contain "
    "samples from several groups, so averaging would mix the groups together. The "
    "samples were analysed individually instead, with the permutations and the "
    "cross-validation folds blocked by replicate. If each file is an independent "
    "repeat, give each one its own replicate number.":
        "已要求先在每個重複內取平均，但每個重複都包含多個組別的樣本，取平均會把不同組別"
        "混在一起。因此改為逐一分析每個樣本，並依重複限制置換與交叉驗證的分折。"
        "若每個檔案都是獨立的重複實驗，請為每個檔案指定各自的重複編號。",
    "After averaging within each replicate, the smallest group has only {n} "
    "unit(s). That is too few to cross-validate, so the classification and "
    "importance results are missing or unstable; the permutation tests still apply.":
        "在每個重複內取平均後，最小的組別只剩 {n} 個單位。這太少，無法進行交叉驗證，"
        "因此分類與重要性結果會缺漏或不穩定；置換檢定仍然有效。",
    "Strong evidence that the groups differ.": "有強力證據顯示組別之間有差異。",
    "Moderate evidence that the groups differ.": "有中等程度的證據顯示組別之間有差異。",
    "Weak or borderline evidence that the groups differ.": "僅有微弱或臨界的證據顯示組別之間有差異。",
    "No detectable difference between the groups.": "組別之間沒有可偵測的差異。",
    "The evidence could not be assessed.": "無法評估證據。",
    "Group pairs that separate: {pairs}.": "可區分的組別配對：{pairs}。",
    "Group pairs that do not separate: {pairs}.": "無法區分的組別配對：{pairs}。",
    "Metrics contributing most to the separation: {metrics}.":
        "對分離貢獻最大的指標：{metrics}。",
    "Read with these limits in mind: {caveats}": "閱讀時請留意以下限制：{caveats}",
    "Separates: {pairs}": "可區分：{pairs}",
    "Does not separate: {pairs}": "無法區分：{pairs}",
    "Main drivers: {metrics}": "主要驅動指標：{metrics}",
    "p not available": "無法取得 p 值",
    "p = {p:.4f}, which is the floor set by the number of permutations rather than a "
    "measured value": "p = {p:.4f}（此為置換次數所決定的下限，並非實際測得的數值）",
    "{n} samples in {k} groups were described by {m} metrics.":
        "{k} 個組別中的 {n} 個樣本，以 {m} 個指標描述。",
    "PERMANOVA on {metric} distances: pseudo-F = {F:.2f}, R2 = {r2:.3f} ({pct:.1f}% "
    "of the multivariate variation is accounted for by the grouping), {p}, {n} "
    "permutations.":
        "以{metric}距離進行 PERMANOVA：pseudo-F = {F:.2f}，R2 = {r2:.3f}"
        "（組別解釋了 {pct:.1f}% 的多變量變異），{p}，{n} 次置換。",
    "PERMDISP (equality of within-group spread): F = {F:.2f}, {p}.":
        "PERMDISP（組內離散程度的同質性）：F = {F:.2f}，{p}。",
    "Because the groups also differ in spread, the PERMANOVA result alone cannot "
    "distinguish a shift in the average from a change in variability.":
        "由於各組的離散程度也不同，單憑 PERMANOVA 的結果無法區分平均的位移與變異程度的改變。",
    "The energy test found a difference in the distributions that PERMANOVA did not: "
    "the groups may differ in shape rather than in average or spread.":
        "能量檢定發現了 PERMANOVA 沒有發現的分布差異：各組的差異可能在於分布形狀，"
        "而非平均或離散程度。",
    " [95% CI {lo:.2f} to {hi:.2f}]": " [95% 信賴區間 {lo:.2f} 至 {hi:.2f}]",
    "Held-out samples were assigned to their group with a balanced accuracy of "
    "{ba:.2f}{ci} against a chance level of {chance:.2f}, using {model} and {cv} "
    "({p}, {n} label permutations).":
        "使用{model}與{cv}，保留樣本被判入正確組別的平衡準確率為 {ba:.2f}{ci}，"
        "機率水準為 {chance:.2f}（{p}，{n} 次標籤置換）。",
    "No replicate structure was supplied, so every sample was treated as an "
    "independent experimental unit. If several samples came from one dish, clutch "
    "or imaging session, supply that column and re-run: the p values here would "
    "otherwise be too small.":
        "未提供重複結構，因此每個樣本都被視為獨立的實驗單位。若多個樣本來自同一培養皿、"
        "同一窩或同一次影像擷取，請提供該欄位並重新執行：否則此處的 p 值會偏小。",
    "A supervised projection was run. Supervised projections separate the groups by "
    "construction and will do so even on random data, so their figures are "
    "illustrations, not evidence; the cross-validated numbers above are the evidence.":
        "本次執行了監督式投影。監督式投影在建構上就會分開組別，即使是隨機資料也一樣，"
        "因此其圖形只是示意而非證據；上方交叉驗證的數值才是證據。",
    "More than 15% of points are poorly placed in {methods}; read those panels for "
    "broad structure only.": "{methods} 中有超過 15% 的點放置不佳；這些面板只適合用來看大致結構。",
    "Group(s) {groups} have fewer than ten samples; estimates for them are unstable "
    "however small the p value.": "組別 {groups} 的樣本少於十個；無論 p 值多小，對它們的估計都不穩定。",
    "{a} vs {b} (balanced accuracy {ba:.2f})": "{a} 對 {b}（平衡準確率 {ba:.2f}）",

    # ======================================================================
    # Methods log
    # ======================================================================
    "{label}, {detail}": "{label}，{detail}",
    "{text} ({refs})": "{text}（{refs}）",
    "Data preparation": "資料前處理",
    "Feature extraction": "特徵擷取",
    "Clustering": "分群",
    "Projection": "投影",
    "Statistics": "統計",
    "Visualization": "視覺化",
    "Software": "軟體",
    "feature scaling and pruning": "特徵縮放與剔除",
    "metrics were scaled with the {scaler} transform and collinear metrics were "
    "pruned at |r| > {r:g}; missing values were handled by '{nan_policy}'":
        "指標以 {scaler} 轉換縮放，並剔除 |r| > {r:g} 的共線指標；缺失值以「{nan_policy}」處理",
    "metrics were scaled with the {scaler} transform; missing values were handled by "
    "'{nan_policy}'": "指標以 {scaler} 轉換縮放；缺失值以「{nan_policy}」處理",
    "batch self-organising map": "批次自組織映射圖",
    "sequential (online) self-organising map": "逐筆（線上）自組織映射圖",
    "XY-fused supervised self-organising map": "XY 融合監督式自組織映射圖",
    "self-organising map with GRLVQ relevance learning": "採 GRLVQ 相關性學習的自組織映射圖",
    "growing self-organising map": "成長型自組織映射圖",
    "self-organising map": "自組織映射圖",
    "trained on the scaled feature matrix, with map quality reported as quantisation "
    "and topographic error": "以縮放後的特徵矩陣訓練，映射圖品質以量化誤差與拓撲誤差報告",
    "The group labels were used during training, so the map separates the groups "
    "partly by construction; report the label weight and judge separation from the "
    "cross-validated statistics.":
        "訓練時使用了組別標籤，因此映射圖對組別的分離有一部分是建構使然；"
        "請報告標籤權重，並以交叉驗證的統計結果判斷分離程度。",
    "second-level clustering of the SOM codebook": "SOM 碼簿的第二層分群",
    "{method} over k = {k_min}-{k_max}, with k chosen by the average rank of three "
    "internal validity indices": "以 {method} 嘗試 k = {k_min}–{k_max}，並依三個內部效度指數的平均排名選出 k",
    "per-metric association tests": "逐指標關聯檢定",
    "one-way ANOVA and Kruskal-Wallis per metric with eta-squared and "
    "epsilon-squared effect sizes, corrected across metrics by the "
    "Benjamini-Hochberg procedure":
        "對每個指標進行單因子變異數分析與 Kruskal-Wallis 檢定，以 eta 平方與 epsilon 平方"
        "作為效應量，並以 Benjamini-Hochberg 程序進行跨指標校正",
    "aggregation to experimental units": "彙整至實驗單位",
    "metrics were averaged within each replicate before testing, so the replicate "
    "rather than the individual is the unit of analysis":
        "檢定前先在每個重複內將指標取平均，使分析單位為重複而非個體",
    "replicate-aware permutation and cross-validation": "考量重複結構的置換與交叉驗證",
    "PERMANOVA": "PERMANOVA",
    "permutational multivariate analysis of variance on {metric} distances, with "
    "R-squared as the effect size": "以{metric}距離進行置換多變量變異數分析，以 R 平方作為效應量",
    "PERMDISP": "PERMDISP",
    "a separate permutation test of homogeneity of multivariate dispersions, because "
    "PERMANOVA rejects for a difference in spread as readily as for a difference in "
    "location":
        "另行以置換檢定檢驗多變量離散程度的同質性，因為 PERMANOVA 對離散程度的差異"
        "與對位置的差異同樣容易拒絕虛無假設",
    "energy k-sample test": "能量 k 樣本檢定",
    "a distribution-free test consistent against any difference in distribution, not "
    "only a shift in the mean": "一種不需分布假設的檢定，對任何分布差異都具一致性，而不僅限於平均的位移",
    "Mahalanobis distance between group centroids": "組別質心之間的馬氏距離",
    "with the pooled within-group covariance shrunk towards a well-conditioned target "
    "before inversion": "反矩陣運算前，先將合併組內共變異數收縮至條件良好的目標矩陣",
    "cross-validated classification": "交叉驗證分類",
    "{model}, evaluated by {cv} and scored by balanced accuracy; significance was "
    "assessed by shuffling the group labels rather than by a binomial test, which is "
    "anti-conservative for cross-validated accuracies":
        "{model}，以{cv}進行評估，並以平衡準確率計分；顯著性以打亂組別標籤的置換檢定評估，"
        "而非二項檢定——後者對交叉驗證準確率過於寬鬆",
    "Haufe transform of the classifier weights": "分類器權重的 Haufe 轉換",
    "classifier weights were converted to activation patterns before interpretation, "
    "because a large weight can belong to a metric that carries no group information "
    "and only cancels noise in another":
        "解讀前先將分類器權重轉換為活化模式，因為權重大的指標可能本身不含組別資訊，"
        "只是用來抵銷另一個指標中的雜訊",
    "permutation importance": "置換重要性",
    "cross-validated permutation importance scored by the loss in balanced accuracy, "
    "computed per metric and per cluster of metrics correlated above |r| = {r:g}":
        "以平衡準確率的損失計分的交叉驗證置換重要性，分別針對單一指標，"
        "以及相關高於 |r| = {r:g} 的指標群計算",
    "effect sizes with bootstrap intervals": "附拔靴法信賴區間的效應量",
    "Hedges' g and the raw difference in measurement units, each with a "
    "bias-corrected and accelerated bootstrap 95% interval":
        "Hedges' g 與以測量單位表示的原始差異，各附偏誤校正加速（BCa）拔靴法 95% 信賴區間",
    "Python analysis stack": "Python 分析套件",
    "NumPy, SciPy, scikit-learn, pandas and matplotlib":
        "NumPy、SciPy、scikit-learn、pandas 與 matplotlib",

    # ======================================================================
    # Figure captions (the report's figure index)
    # ======================================================================
    "The conclusion, generated from the numbers in the panels below.":
        "結論，由下方各面板中的數值自動產生。",
    "Whether the groups differ, and whether the difference is a shift in the average "
    "or a change in within-group spread.":
        "組別是否不同，以及差異來自平均的位移還是組內離散程度的改變。",
    "Which specific pairs of groups differ.": "具體是哪些組別配對之間有差異。",
    "Cross-validated group assignment against a permutation null.":
        "交叉驗證的組別判別，並與置換虛無分布對照。",
    "Which metrics carry the difference, after the Haufe transform that separates "
    "them from suppressor variables.": "經 Haufe 轉換排除抑制變數後，承載差異的指標。",
    "How much held-out accuracy each metric, and each correlated cluster of metrics, "
    "is worth.": "每個指標及每個相關指標群對保留樣本準確率的貢獻。",
    "Standardised effect size per metric with bootstrap intervals.":
        "各指標的標準化效應量，附拔靴法信賴區間。",
    "{metric} by group, showing every individual and each replicate's own mean.":
        "依組別呈現 {metric}，顯示每個個體以及每個重複各自的平均。",
    "{metric}: the size of the difference, with its uncertainty.":
        "{metric}：差異的大小及其不確定性。",
    "Every projection that was run, side by side with its quality score.":
        "所有已執行的投影並列比較，附其品質分數。",
    "How much of each neighbourhood each projection preserved, across all scales.":
        "每個投影在各尺度下保留了多少鄰域。",
    "The leading projections on one row for direct comparison.": "主要投影並排於一列，方便直接比較。",
    "{method} projection with metric-direction arrows.": "{method} 投影，附指標方向箭頭。",
    "Which points {method} placed unreliably.": "{method} 將哪些點放置得不可靠。",
    "{method} in-sample against out-of-fold -- the panel that separates a real "
    "difference from one the method was handed.":
        "{method} 的樣本內與折外結果對照——這個面板能區分真實的差異與方法本身被給予的差異。",
    "How much the projections agree about who is next to whom.":
        "各投影對「誰與誰相鄰」的一致程度。",
    "How much of each layout is the random seed.": "每個配置中有多少是亂數種子造成的。",
    "Trustworthiness and continuity of each projection.": "各投影的可信度與連續性。",
    "Where each group's samples land on the map, and how mixed each node is.":
        "各組樣本落在映射圖的哪些位置，以及每個節點的混雜程度。",
    "Node composition as pie glyphs.": "以圓餅符號呈現的節點組成。",
    "One map per group, with node opacity graded by occupancy.":
        "每組一張映射圖，節點不透明度依佔用程度分級。",
    "The same maps split by replicate, to show whether the pattern holds in each.":
        "同樣的映射圖依重複拆分，以顯示模式是否在每個重複中都成立。",
    "Distances between neighbouring nodes: the map's own cluster boundaries.":
        "相鄰節點間的距離：映射圖本身的群集邊界。",
    "How many samples each node captured.": "每個節點捕捉到多少樣本。",
    "Each metric's value across the map, in its original units.":
        "各指標在映射圖上的數值分布，以原始單位表示。",
    "The map divided into behavioural clusters.": "劃分為行為群集的映射圖。",
    "Why that number of clusters was chosen.": "為何選擇這個群集數。",
    "What distinguishes each behavioural cluster, in measurement units.":
        "以測量單位呈現各行為群集的區別特徵。",
    "The direction each metric increases across the map.": "各指標在映射圖上遞增的方向。",
    "All metric directions on one polar plot: metrics at the same bearing are "
    "redundant.": "所有指標方向畫在同一張極座標圖上：方位相同的指標彼此重複。",
    "{metric} across the map.": "{metric} 在映射圖上的分布。",
    "Where {group} sits more often than chance predicts.":
        "{group} 出現頻率高於機率預期的位置。",
    "Training diagnostics for the map.": "映射圖的訓練診斷。",
    "Per-metric effect size against multivariate importance.":
        "各指標的效應量與多變量重要性之對照。",
    "Group means per metric, standardised.": "各指標的組平均（標準化）。",
    "Distribution of the strongest metrics, by group.": "最強指標依組別的分布。",
    "Which metrics are measuring the same thing.": "哪些指標在測量同一件事。",

    # ======================================================================
    # The report
    # ======================================================================
    "Multivariate analysis of locomotion metrics": "運動指標的多變量分析",
    "{title} (translation)": "{title}（中文翻譯）",
    "Methods -- {title} (translation)": "方法——{title}（中文翻譯）",
    "Generated {date} by SOMTrack {version}": "由 SOMTrack {version} 於 {date} 產生",
    "This is a translation of the English report above. Figures, table contents, "
    "metric and group names and the reference list are kept in English, so every "
    "value can be matched between the two versions.":
        "本文為上方英文報告的中文翻譯。圖表、表格內容、指標與組別名稱以及參考文獻清單"
        "均維持英文，方便兩個版本之間逐一對照每個數值。",
    "English": "English",
    "Translation": "中文翻譯",
    "Data": "資料",
    "{n} samples described by {m} metrics, in {k} groups: {counts}.":
        "共 {n} 個樣本，以 {m} 個指標描述，分屬 {k} 個組別：{counts}。",
    "{n} metrics were dropped before analysis ({names}).": "分析前移除了 {n} 個指標（{names}）。",
    "Do the groups differ?": "組別之間有差異嗎？",
    "PERMANOVA on {metric} distances gave pseudo-F = {F:.2f} with R2 = {r2:.3f} and "
    "p = {p:.4f} over {n} permutations. The grouping therefore accounts for "
    "{pct:.1f}% of the multivariate variation.":
        "以{metric}距離進行 PERMANOVA，經 {n} 次置換得到 pseudo-F = {F:.2f}、"
        "R2 = {r2:.3f}、p = {p:.4f}。因此組別解釋了 {pct:.1f}% 的多變量變異。",
    "PERMDISP, which asks the separate question of whether the groups differ in how "
    "variable they are, gave F = {F:.2f}, p = {p:.4f}.":
        "PERMDISP 另外檢驗各組的變異程度是否不同，結果為 F = {F:.2f}、p = {p:.4f}。",
    "The energy k-sample test, which responds to any difference in distribution "
    "rather than only to a shift in the average, gave p = {p:.4f}.":
        "能量 k 樣本檢定會對任何分布差異產生反應，而不僅是平均的位移；其結果為 p = {p:.4f}。",
    "Omnibus tests": "整體檢定",
    "Every pair of groups, FDR-corrected": "所有組別配對（經 FDR 校正）",
    "Can new samples be assigned to a group?": "新樣本能被判入正確的組別嗎？",
    " (95% CI {lo:.2f} to {hi:.2f})": "（95% 信賴區間 {lo:.2f} 至 {hi:.2f}）",
    "Using {model} and {cv}, held-out samples were assigned to their group with a "
    "balanced accuracy of {ba:.3f}{ci}, against a chance level of {chance:.3f}. "
    "Shuffling the labels {n} times gave p = {p:.4f}. Cohen's kappa was {kappa:.3f}.":
        "使用{model}與{cv}，保留樣本被判入正確組別的平衡準確率為 {ba:.3f}{ci}，"
        "機率水準為 {chance:.3f}。將標籤打亂 {n} 次得到 p = {p:.4f}。"
        "Cohen's kappa 為 {kappa:.3f}。",
    "Confusion matrix (out-of-fold predictions)": "混淆矩陣（折外預測）",
    "Separability of each pair of groups": "各組別配對的可區分程度",
    "Which metrics drive the difference?": "哪些指標驅動了差異？",
    "Classifier weights are reported next to Haufe-transformed activation patterns. "
    "The weights say how the model extracts the signal and can be large for a metric "
    "that carries none; the activation pattern says which metrics actually covary "
    "with the group difference, and is the column to read.":
        "分類器權重與經 Haufe 轉換的活化模式並列呈現。權重說明模型如何擷取訊號，"
        "即使指標本身不含訊號，權重也可能很大；活化模式則說明哪些指標真正與組別差異共變，"
        "應以此欄為準。",
    "Classifier weights and activation patterns": "分類器權重與活化模式",
    "Permutation importance measures how much balanced accuracy is lost when one "
    "metric is shuffled, averaged over {n} repeats within each cross-validation fold.":
        "置換重要性衡量打亂單一指標時平衡準確率損失多少，並在每個交叉驗證折內重複 {n} 次取平均。",
    "Permutation importance, per metric": "置換重要性（單一指標）",
    "Metrics correlated above |r| = {r:g} were also permuted as whole clusters, "
    "because shuffling one member of a correlated group understates all of them: the "
    "model simply reads the others.":
        "相關高於 |r| = {r:g} 的指標也以整群方式置換，因為只打亂相關指標群中的一員會低估"
        "所有成員的重要性：模型只會改讀其他成員。",
    "Permutation importance, per correlated cluster": "置換重要性（相關指標群）",
    "Effect sizes are given in the original measurement units with bias-corrected "
    "bootstrap confidence intervals, so the size of each difference can be judged "
    "independently of its p value.":
        "效應量以原始測量單位表示，並附偏誤校正的拔靴法信賴區間，因此每個差異的大小可以"
        "獨立於其 p 值來判斷。",
    "Effect size per metric, against the reference group": "各指標相對於參考組的效應量",
    "Projections": "投影",
    "Every projection is reported with its neighbourhood preservation, so a picture "
    "can be judged before it is believed. Trustworthiness penalises neighbours the "
    "projection invented; continuity penalises neighbours it lost; the area under the "
    "R_NX curve summarises both across all neighbourhood sizes and is comparable "
    "between methods.":
        "每個投影都附有其鄰域保留程度，讓圖形在被採信之前先接受評估。可信度會懲罰投影憑空"
        "製造的鄰居；連續性會懲罰投影遺失的鄰居；R_NX 曲線下面積則綜合所有鄰域大小下的"
        "兩者，可在方法之間比較。",
    "Across the projections that were run, neighbouring samples agreed on average "
    "{pct:.0f}% of the time. Structure that survives several projections is a "
    "property of the data; structure visible in only one is a property of that "
    "algorithm.":
        "在已執行的各投影之間，相鄰樣本平均有 {pct:.0f}% 的時間一致。在多種投影中都存在的"
        "結構是資料本身的特性；只在單一投影中可見的結構，則是該演算法的特性。",
    "Shared nearest neighbours between projections": "各投影之間共有的最近鄰",
    "Supervised projections were run and are shown both in-sample and out-of-fold. A "
    "supervised projection separates the groups by construction and does so on "
    "random data too, so its in-sample panel is an illustration; the out-of-fold "
    "panel and the cross-validated score are the evidence.":
        "本次執行了監督式投影，並同時呈現樣本內與折外結果。監督式投影在建構上就會分開組別，"
        "連隨機資料也不例外，因此其樣本內面板只是示意；折外面板與交叉驗證分數才是證據。",
    "A {w} x {h} {lattice} map was trained for {epochs} epochs with the {algorithm} "
    "algorithm.": "以 {algorithm} 演算法訓練一個 {w} × {h} 的{lattice}網格映射圖，"
                  "共 {epochs} 個訓練週期。",
    "Map quality: {values}": "映射圖品質：{values}",
    "The codebook was divided into {k} behavioural clusters by {method}, chosen by "
    "the average rank of the silhouette, Davies-Bouldin and Calinski-Harabasz "
    "indices.":
        "以 {method} 將碼簿劃分為 {k} 個行為群集，群集數依輪廓係數、Davies-Bouldin 與 "
        "Calinski-Harabasz 指數的平均排名選出。",
    "Methods": "方法",
    "The text below describes the steps this run actually performed, with the "
    "parameters it used. Citations are given in the form used by the reference list "
    "that follows.":
        "以下文字描述本次執行實際進行的步驟及所用參數。引用格式與後附的參考文獻清單一致。",
    "The text below describes the steps this run actually performed, with the "
    "parameters it used.": "以下文字描述本次執行實際進行的步驟及所用參數。",
    "Caveats attached to the methods above.": "上述方法附帶的注意事項。",
    "Caveats": "注意事項",
    "References": "參考文獻",
    "The reference list is the one at the end of the English report above; "
    "bibliographic entries are not translated.":
        "參考文獻清單即上方英文報告末尾所列；書目資料不予翻譯。",
    "The reference list is the one at the end of the English section above; "
    "bibliographic entries are not translated.":
        "參考文獻清單即上方英文部分末尾所列；書目資料不予翻譯。",
    "Reproducibility": "可重現性",
    "SOMTrack version": "SOMTrack 版本",
    "Python": "Python",
    "Platform": "平台",
    "Config file": "設定檔",
    "Generated": "產生時間",
    "Re-running `somtrack run` with the saved `analysis_config.json` reproduces every "
    "number above.": "以儲存的 `analysis_config.json` 重新執行 `somtrack run`，即可重現上述所有數值。",
    "Generated by SOMTrack {version} on {date}.": "由 SOMTrack {version} 於 {date} 產生。",
    "Figures were produced with matplotlib; PDF and SVG output embeds text as "
    "editable text (TrueType, fonttype 42).":
        "圖表以 matplotlib 製作；PDF 與 SVG 輸出會將文字嵌入為可編輯文字（TrueType，fonttype 42）。",

    # ======================================================================
    # Metric catalogue: categories, names, descriptions
    # ======================================================================
    "Basic kinematics": "基本運動學",
    "Angular / directional": "角度／方向",
    "Path geometry": "路徑幾何",
    "Diffusion (MSD)": "擴散（MSD）",
    "Persistence & memory": "持續性與記憶",
    "Intermittency (CTRW)": "間歇性（CTRW）",
    "Speed distribution": "速度分布",
    "Oscillation & biophysics": "振盪與生物物理",
    "Position": "位置",
    "Morphology / intensity": "形態／強度",

    "Track length": "軌跡長度",
    "Number of detections in the track.": "軌跡中的偵測點數。",
    "Track duration": "軌跡持續時間",
    "Elapsed time from first to last detection.": "從第一個到最後一個偵測點所經過的時間。",
    "Mean speed": "平均速度",
    "Trimmed mean of instantaneous speed.": "瞬時速度的截尾平均。",
    "Speed SD": "速度標準差",
    "Trimmed SD of instantaneous speed.": "瞬時速度的截尾標準差。",
    "Mean acceleration": "平均加速度",
    "Trimmed mean of the signed tangential acceleration.": "帶正負號切向加速度的截尾平均。",
    "Acceleration SD": "加速度標準差",
    "Trimmed SD of tangential acceleration.": "切向加速度的截尾標準差。",
    "Path length": "路徑長度",
    "Total distance travelled along the track.": "沿軌跡移動的總距離。",
    "Mean angular velocity": "平均角速度",
    "Trimmed mean of the signed turning rate.": "帶正負號轉向速率的截尾平均。",
    "Angular velocity SD": "角速度標準差",
    "Trimmed SD of the turning rate.": "轉向速率的截尾標準差。",
    "Mean angular acceleration": "平均角加速度",
    "Trimmed mean of the change in turning rate.": "轉向速率變化量的截尾平均。",
    "Angular acceleration SD": "角加速度標準差",
    "Trimmed SD of angular acceleration.": "角加速度的截尾標準差。",
    "Mean absolute meander": "平均絕對蜿蜒度",
    "Turning per unit path length (curvature proxy).": "每單位路徑長度的轉向量（曲率的替代指標）。",
    "Meander SD": "蜿蜒度標準差",
    "SD of turning per unit path length.": "每單位路徑長度轉向量的標準差。",
    "Mean heading": "平均行進方向",
    "Circular mean of step headings (replaces the linear angle average).":
        "各步行進方向的圓形平均（取代線性角度平均）。",
    "Directional concentration R": "方向集中度 R",
    "Mean resultant length of headings; 1 = perfectly straight bearing.":
        "行進方向的平均合成向量長度；1 = 方位完全筆直。",
    "Heading circular SD": "行進方向圓形標準差",
    "Circular standard deviation of step headings.": "各步行進方向的圓形標準差。",
    "Rayleigh p (directionality)": "Rayleigh p（方向性）",
    "Rayleigh test against a uniform heading distribution.": "以 Rayleigh 檢定對照均勻的行進方向分布。",
    "Mean |turn angle|": "平均 |轉向角|",
    "Mean absolute turn between consecutive steps.": "相鄰兩步之間轉向角絕對值的平均。",
    "Turn bias (L/R)": "轉向偏好（左／右）",
    "Mean signed turn; non-zero indicates a circling bias.": "帶正負號轉向角的平均；非零表示有繞圈傾向。",
    "Turn-angle kurtosis": "轉向角峰度",
    "Peakedness of the turn distribution; high = long straight runs with rare sharp "
    "turns.": "轉向分布的尖峰程度；高 = 長距離直行，偶爾急轉。",
    "Turn-angle entropy": "轉向角熵",
    "Shannon entropy of the binned turn distribution; low = stereotyped turning.":
        "分箱後轉向分布的 Shannon 熵；低 = 轉向模式刻板。",
    "Net displacement": "淨位移",
    "Straight-line distance from first to last position.": "從第一個到最後一個位置的直線距離。",
    "Straightness index": "直線度指數",
    "Net displacement / path length (confinement ratio).": "淨位移／路徑長度（侷限比）。",
    "Tortuosity": "曲折度",
    "Path length / net displacement.": "路徑長度／淨位移。",
    "Sinuosity": "蜿蜒指數",
    "Bovet & Benhamou sinuosity index of the correlated random walk.":
        "相關隨機漫步的 Bovet & Benhamou 蜿蜒指數。",
    "Radius of gyration": "迴轉半徑",
    "RMS distance of the track from its own centroid.": "軌跡相對於其自身質心的均方根距離。",
    "Convex hull area": "凸包面積",
    "Area explored, as the convex hull of all positions.": "探索的面積，以所有位置的凸包計算。",
    "Convex hull perimeter": "凸包周長",
    "Perimeter of the explored area.": "探索區域的周長。",
    "Exploration ratio": "探索比",
    "Hull area / (pi * Rg^2); 1 = isotropic filling, <1 = elongated or reused path.":
        "凸包面積／(pi * Rg^2)；1 = 各向均勻填滿，<1 = 路徑細長或重複使用。",
    "Bounding-box aspect": "外接框長寬比",
    "Long/short axis ratio of the PCA-aligned bounding box.": "以 PCA 對齊之外接框的長軸／短軸比。",
    "Katz fractal dimension": "Katz 碎形維度",
    "Path complexity; 1 = straight line, higher = more convoluted.":
        "路徑複雜度；1 = 直線，越高越曲折。",
    "MSD anomalous exponent": "MSD 異常擴散指數",
    "Slope of log MSD vs log lag: 1 = Brownian, >1 super-diffusive, <1 confined.":
        "log MSD 對 log 時間延遲的斜率：1 = 布朗運動，>1 超擴散，<1 受侷限。",
    "Generalised diffusion coefficient": "廣義擴散係數",
    "Prefactor of the MSD power-law fit.": "MSD 冪律擬合的前置係數。",
    "MSD fit R^2": "MSD 擬合 R^2",
    "Goodness of the MSD power-law fit; low values invalidate alpha and D.":
        "MSD 冪律擬合的適配度；數值低時 alpha 與 D 不可採信。",
    "Directional correlation time": "方向相關時間",
    "Lag at which <cos(delta heading)> falls to 1/e.": "<cos(行進方向變化量)> 降至 1/e 時的時間延遲。",
    "Persistence length": "持續長度",
    "Directional correlation time x mean speed.": "方向相關時間 × 平均速度。",
    "Speed correlation time": "速度相關時間",
    "Lag at which the speed autocorrelation falls to 1/e.": "速度自相關降至 1/e 時的時間延遲。",
    "Speed Hurst exponent (DFA)": "速度 Hurst 指數（DFA）",
    "Detrended fluctuation exponent of the speed series; >0.5 = persistent bursts.":
        "速度序列的去趨勢波動指數；>0.5 = 持續性的爆發。",
    "Mean halt duration": "平均停頓時間",
    "Mean accumulated pause time (legacy definition).": "累積停頓時間的平均（舊版定義）。",
    "Halt duration SD": "停頓時間標準差",
    "SD of accumulated pause time.": "累積停頓時間的標準差。",
    "Fraction of time moving": "移動時間比例",
    "Proportion of frames above the halt speed threshold.": "速度高於停頓門檻的影格比例。",
    "Stop frequency": "停止頻率",
    "Number of move-to-pause transitions per unit time.": "每單位時間由移動轉為停頓的次數。",
    "Mean run duration": "平均移動持續時間",
    "Mean length of an uninterrupted moving bout.": "一段不間斷移動的平均長度。",
    "Mean pause duration": "平均停頓持續時間",
    "Mean length of an uninterrupted pause bout.": "一段不間斷停頓的平均長度。",
    "Burstiness B": "爆發性 B",
    "Goh-Barabasi burstiness of run durations; >0 = bursty, <0 = regular.":
        "移動持續時間的 Goh-Barabasi 爆發性；>0 = 爆發式，<0 = 規律。",
    "CTRW memory M": "CTRW 記憶 M",
    "Lag-1 correlation of consecutive run durations.": "相鄰移動持續時間的 lag-1 相關。",
    "Peak speed": "峰值速度",
    "95th-percentile speed, robust to tracking spikes.": "第 95 百分位數速度，不受追蹤突波影響。",
    "Speed CV": "速度變異係數",
    "Coefficient of variation of speed.": "速度的變異係數。",
    "Speed skewness": "速度偏態",
    "Asymmetry of the speed distribution.": "速度分布的不對稱程度。",
    "RMS acceleration": "均方根加速度",
    "Root-mean-square tangential acceleration (effort proxy).": "切向加速度的均方根（出力的替代指標）。",
    "RMS jerk": "均方根急動度",
    "Root-mean-square rate of change of acceleration (smoothness proxy).":
        "加速度變化率的均方根（平順度的替代指標）。",
    "Turning beat frequency": "轉向擺動頻率",
    "Dominant frequency of the angular-velocity series (tail/cilia beat proxy).":
        "角速度序列的主頻率（尾部／纖毛擺動的替代指標）。",
    "Beat spectral purity": "擺動頻譜純度",
    "Power at the dominant frequency / total power; high = regular rhythmic beating.":
        "主頻率功率／總功率；高 = 規律的節律性擺動。",
    "Speed oscillation frequency": "速度振盪頻率",
    "Dominant frequency of the speed series (stroke cycle proxy).":
        "速度序列的主頻率（划動週期的替代指標）。",
    "Lateral oscillation amplitude": "側向振盪振幅",
    "RMS deviation of the path from its smoothed centre line.": "路徑偏離其平滑中心線的均方根。",
    "Strouhal number": "Strouhal 數",
    "f x 2A / U; efficient undulatory swimming sits near 0.2-0.4.":
        "f × 2A / U；有效率的波動式游泳約落在 0.2–0.4。",
    "Reynolds number": "Reynolds 數",
    "rho x U x L / mu in water at 25 C; needs a body-length column or estimated "
    "diameter.": "25 °C 水中的 rho × U × L / mu；需要體長欄位或估計直徑。",
    "Speed in body lengths": "以體長計的速度",
    "Mean speed normalised by body length.": "以體長標準化的平均速度。",
    "Mean X (relative)": "平均 X（相對）",
    "Mean X position relative to the track's own minimum.": "相對於該軌跡自身最小值的平均 X 位置。",
    "Mean Y (relative)": "平均 Y（相對）",
    "Mean Y position relative to the track's own minimum.": "相對於該軌跡自身最小值的平均 Y 位置。",
    "XY dispersion": "XY 離散度",
    "Geometric mean of the X and Y positional SDs.": "X 與 Y 位置標準差的幾何平均。",
    "Mean area": "平均面積",
    "Mean segmented body area.": "分割出之身體面積的平均。",
    "Area SD": "面積標準差",
    "SD of body area (shape change / rotation proxy).": "身體面積的標準差（形狀變化／旋轉的替代指標）。",
    "Mean major axis": "平均長軸",
    "Mean fitted-ellipse major axis.": "擬合橢圓長軸的平均。",
    "Major axis SD": "長軸標準差",
    "SD of the major axis.": "長軸的標準差。",
    "Mean minor axis": "平均短軸",
    "Mean fitted-ellipse minor axis.": "擬合橢圓短軸的平均。",
    "Minor axis SD": "短軸標準差",
    "SD of the minor axis.": "短軸的標準差。",
    "Body aspect ratio": "身體長寬比",
    "Major / minor axis; elongation of the body.": "長軸／短軸；身體的細長程度。",
    "Aspect ratio CV": "長寬比變異係數",
    "Variability of elongation, i.e. body deformation during swimming.":
        "細長程度的變異，即游泳時的身體形變。",
    "Mean body orientation": "平均身體方向",
    "Circular mean of the fitted-ellipse orientation.": "擬合橢圓方向的圓形平均。",
    "Body orientation circular SD": "身體方向圓形標準差",
    "Circular SD of body orientation.": "身體方向的圓形標準差。",
    "Mean yaw drift": "平均偏航漂移",
    "Mean angle between body axis and direction of travel (slip / crabbing).":
        "身體軸與行進方向之間夾角的平均（側滑／斜行）。",
    "Yaw drift SD": "偏航漂移標準差",
    "SD of the body-axis / travel-direction angle.": "身體軸與行進方向夾角的標準差。",
    "Mean intensity": "平均強度",
    "Mean particle intensity.": "粒子強度的平均。",
    "Intensity SD": "強度標準差",
    "SD of particle intensity.": "粒子強度的標準差。",
    "Mean focus index": "平均對焦指數",
    "Per-track normalised intensity SD; a relative depth-of-focus proxy, not a "
    "calibrated Z.": "各軌跡標準化後的強度標準差；為相對景深的替代指標，並非校正過的 Z 值。",
    "Focus index SD": "對焦指數標準差",
    "Variability of the focus index, i.e. vertical excursion proxy.":
        "對焦指數的變異，即垂直位移的替代指標。",

    # ======================================================================
    # Hover help: what each setting does, in plain language
    # ======================================================================
    # the window
    "Load coordinate tables from a tracker, or a ready-made table of measurements.":
        "載入追蹤軟體輸出的座標表格，或已整理好的測量值表格。",
    "Choose which locomotion metrics to compute for each track, then compute them.":
        "選擇要為每條軌跡計算哪些運動指標，然後進行計算。",
    "Choose which metrics go into the analysis and how they are scaled.":
        "選擇哪些指標要納入分析，以及如何縮放。",
    "Choose the question, the methods and the statistics, then run the analysis.":
        "選擇要回答的問題、使用的方法與統計檢定，然後執行分析。",
    "The conclusion, the figures and the tables of the last run.":
        "上一次執行的結論、圖表與表格。",
    "Compare the projections with each other, and scan their settings.":
        "比較各種投影的結果，並掃描它們的參數設定。",
    "Write the figures, the tables and the report to a folder.":
        "將圖表、表格與報告寫入資料夾。",
    "Ready. Rest the mouse on a setting's name to see what it does.":
        "就緒。將滑鼠停在設定名稱上，即可看到它的用途說明。",
    "&View": "檢視(&V)",
    "Theme": "佈景主題",
    "Settings loaded from {path}.": "已從 {path} 載入設定。",

    # 1. data source
    "One file is one recording, such as one movie. Drop files here or use "
    "'Add files...'.":
        "一個檔案代表一次錄影，例如一部影片。可將檔案拖曳到這裡，或按「加入檔案...」。",
    "The treatment or condition the file belongs to. Files with the same group are "
    "pooled and compared with the other groups.":
        "此檔案所屬的處理或實驗條件。組別相同的檔案會合併在一起，再與其他組別比較。",
    "Which repeat of the treatment the file is: 1, 2, 3... Files recorded together "
    "(same day, dish or session) should share a number; repeats done separately "
    "should not.":
        "此檔案是該處理的第幾次重複：1、2、3……。同一次錄製的檔案（同一天、同一培養皿"
        "或同一場次）應使用相同編號；分開進行的重複則應使用不同編號。",
    "The column that says which track, i.e. which animal, each row belongs to. Rows "
    "with the same ID are joined into one track.":
        "指出每一列屬於哪條軌跡（也就是哪一隻動物）的欄位。ID 相同的列會串成同一條軌跡。",
    "Horizontal position in each frame. Read as pixels unless the box 'X/Y and T "
    "columns are already in physical units' is ticked.":
        "每個影格中的水平位置。除非勾選「X/Y 與 T 欄位已是物理單位」，否則以像素讀取。",
    "Vertical position in each frame. Read as pixels unless the box 'X/Y and T "
    "columns are already in physical units' is ticked.":
        "每個影格中的垂直位置。除非勾選「X/Y 與 T 欄位已是物理單位」，否則以像素讀取。",
    "The frame number or time of each row. It puts the positions in order and turns "
    "distances into speeds.":
        "每一列的影格編號或時間。用來排列位置的先後順序，並把距離換算成速度。",
    "A column naming the treatment of each row. Leave it at (none) to use the group "
    "typed in the file list instead.":
        "標示每一列所屬處理的欄位。保持「（無）」則改用上方檔案清單中填寫的組別。",
    "A column naming the replicate of each row. Leave it at (none) to use the "
    "replicate number in the file list instead.":
        "標示每一列所屬重複的欄位。保持「（無）」則改用上方檔案清單中的重複編號。",
    "Size of the detected object in each frame. Adds the body-area metrics.":
        "每個影格中偵測到的物體大小。提供後可計算身體面積相關指標。",
    "Long axis of the ellipse fitted to the animal. Adds the body length and "
    "body-shape metrics.":
        "擬合在動物身上之橢圓的長軸。提供後可計算體長與體型相關指標。",
    "Short axis of the fitted ellipse. Together with the long axis it adds the "
    "body-shape metrics.":
        "擬合橢圓的短軸。與長軸搭配，可計算體型相關指標。",
    "Angle of the body axis. Adds the metrics that compare where the body points "
    "with where the animal moves.":
        "身體軸的角度。提供後可計算「身體朝向」與「實際移動方向」之間差異的指標。",
    "Average brightness of the object. Adds the intensity metrics.":
        "物體的平均亮度。提供後可計算強度相關指標。",
    "Spread of brightness inside the object. Adds the focus index, a rough stand-in "
    "for depth.":
        "物體內部亮度的離散程度。提供後可計算對焦指數，作為深度的粗略替代指標。",
    "Object size estimated by the tracker. Used as the body length when there is no "
    "ellipse column.":
        "追蹤軟體估計的物體大小。沒有橢圓欄位時，以此作為體長。",
    "Use this if you have a position for every frame from a tracker, such as the "
    "TrackMate spots table. SOMTrack works out the locomotion metrics for you.":
        "若你有追蹤軟體輸出的逐格位置（例如 TrackMate 的 spots 表格），請選這個。"
        "SOMTrack 會替你計算運動指標。",
    "Use this if you already have one row per animal or track, with the measurements "
    "in columns. The metrics step is skipped.":
        "若你已有「每隻動物或每條軌跡一列、各測量值各佔一欄」的表格，請選這個。"
        "將會略過指標計算步驟。",
    "A preview of the first table, to check that the columns were read correctly.":
        "第一個表格的預覽，用來確認欄位是否讀取正確。",
    "How long one pixel is in real units, for example 1.6 um per pixel. Every "
    "distance and speed is multiplied by it.":
        "一個像素在實際單位中有多長，例如每像素 1.6 um。所有距離與速度都會乘上此值。",
    "The unit lengths are reported in. Type your own if it is not in the list.":
        "報告長度時使用的單位。清單中沒有的話可自行輸入。",
    "How long one frame lasts, for example 0.05 s when filming at 20 frames per "
    "second. Every time and speed uses it.":
        "一個影格持續多久，例如以每秒 20 格拍攝時為 0.05 s。所有時間與速度都會用到此值。",
    "The unit times are reported in. Type your own if it is not in the list.":
        "報告時間時使用的單位。清單中沒有的話可自行輸入。",
    "Tick this if the table already gives positions in um or mm and time in "
    "seconds. The two scales above are then ignored.":
        "若表格中的位置已是 um 或 mm、時間已是秒，請勾選此項。上方兩個尺度將不再使用。",
    "Tracks with fewer detected points than this are left out: a very short track "
    "gives unreliable metrics.":
        "偵測點數少於此值的軌跡會被排除：太短的軌跡算出的指標並不可靠。",
    "The column that names each row, i.e. each animal or track. Optional: rows are "
    "numbered if it is (none).":
        "為每一列（每隻動物或每條軌跡）命名的欄位。可不填：設為「（無）」時會自動編號。",
    "The column with the treatment of each row. The groups are what the statistics "
    "compare.":
        "標示每一列所屬處理的欄位。統計檢定比較的就是這些組別。",
    "The column saying which experiment, day, dish or batch each row came from. "
    "Optional, but it tells the statistics which samples are not independent of "
    "each other.":
        "標示每一列來自哪一次實驗、哪一天、哪個培養皿或批次的欄位。可不填，"
        "但有了它，統計檢定才知道哪些樣本彼此並不獨立。",
    "The numeric columns to analyse. Leave out ID numbers, frame counts and anything "
    "else that is not a measurement.":
        "要分析的數值欄位。請排除 ID 編號、影格數等任何不是測量值的欄位。",

    # 2. metrics
    "Works out every ticked metric for every track. Needed before the next step; "
    "run it again after changing the selection.":
        "為每條軌跡計算所有勾選的指標。進入下一步前必須先完成；更改選擇後請重新計算。",

    # 3. feature matrix
    "Ticked metrics go into the map, the projections and the statistics.":
        "勾選的指標會納入映射圖、投影與統計分析。",
    "What to do when a metric could not be worked out for a sample. Filling in the "
    "median keeps every sample; the other two choices drop the sample, or the whole "
    "metric, instead.":
        "當某個樣本的某個指標無法計算時該怎麼處理。以中位數填補會保留所有樣本；"
        "另外兩個選項則會改為移除該樣本，或移除整個指標。",
    "A metric with the same value for every sample carries no information and is "
    "removed.":
        "所有樣本數值都相同的指標不含任何資訊，會被移除。",
    "Mean, spread and range of every metric before scaling, to spot a metric that "
    "is mostly missing or has an odd range.":
        "縮放前每個指標的平均、離散程度與範圍，可用來找出大多缺失或範圍異常的指標。",

    # 4. analysis
    "Each choice fills in a ready-made set of methods and settings for that "
    "question. It is only a starting point: everything below can still be changed.":
        "每個選項都會為該問題填入一組現成的方法與設定。這只是起點：下方所有項目仍可自行修改。",
    "A projection draws the many metrics of every sample as one point on a flat "
    "picture. Each method draws it in its own way; tick the ones to run, and rest "
    "the mouse on a name to read what it does.":
        "投影會把每個樣本的眾多指標畫成平面圖上的一個點。每種方法的畫法各不相同；"
        "勾選要執行的方法，並將滑鼠停在名稱上即可閱讀其說明。",
    "Tick this to allow the supervised projections below. They show how groups you "
    "have already shown to differ are arranged; they cannot show that the groups "
    "differ.":
        "勾選後才能使用下方的監督式投影。它們可用來呈現「已證實不同」的組別如何分布，"
        "但無法證明組別之間有差異。",
    "The statistical tests that decide whether the groups really differ, and how "
    "much. This is what the conclusion is based on.":
        "判斷組別是否真的不同、差異有多大的統計檢定。結論就是依據這些檢定得出的。",
    "Settings of the SOM, which lays similar samples next to each other on a grid "
    "of nodes.":
        "SOM 的設定。SOM 會把相似的樣本排在節點網格上彼此相鄰的位置。",
    "Groups neighbouring nodes of the map into a few types of behaviour.":
        "將映射圖上相鄰的節點歸併為少數幾種行為類型。",
    "The classifier that tries to tell each sample's group from its metrics on data "
    "it was not trained on. The regularised linear discriminant is a safe default; "
    "random forest also catches differences that are not a straight line.":
        "用來判別樣本組別的分類器：它只根據指標，在未參與訓練的資料上猜出每個樣本的組別。"
        "正則化線性判別是穩妥的預設；隨機森林還能捕捉非線性的差異。",
    "Let SOMTrack pick the size of the grid from the number of samples: about 5 x "
    "the square root of N nodes.":
        "由 SOMTrack 依樣本數決定網格大小：約為 5 × √N 個節點。",
    "Nodes across and down. A bigger map shows finer detail but leaves more nodes "
    "empty.":
        "橫向與縱向的節點數。映射圖越大，細節越精細，但空節點也越多。",
    "Shape of the grid. Hexagonal gives every node six neighbours and is the usual "
    "choice; rectangular gives four.":
        "網格的形狀。六角形讓每個節點有六個鄰居，是一般的選擇；矩形則為四個。",
    "Joins opposite edges, so the map has no border and samples do not pile up "
    "along it. The map is harder to read, because the edges wrap round.":
        "把相對的邊緣接起來，讓映射圖沒有邊界，樣本就不會堆積在邊緣。"
        "但由於邊緣會繞回另一側，映射圖較難判讀。",
    "How many passes over the data the map is trained for. More is slower; 200 is "
    "plenty for most data sets.":
        "映射圖訓練時把資料完整走過幾遍。次數越多越慢；大多數資料集 200 次就足夠。",
    "Online and growing SOM only. How strongly each sample pulls the map towards "
    "itself: larger learns faster but less smoothly.":
        "僅用於線上逐筆與成長型 SOM。每個樣本把映射圖拉向自己的力道："
        "數值越大學得越快，但越不平順。",
    "How fast the training neighbourhood shrinks, as a fraction of the epochs. "
    "Smaller values give a more detailed but patchier map.":
        "訓練時鄰域縮小的速度，以訓練週期的比例表示。數值越小，映射圖越細緻，但也越零碎。",
    "Growing SOM only. Lower values grow a bigger, more detailed map.":
        "僅用於成長型 SOM。數值越低，長出的映射圖越大、越細緻。",
    "Keeps a copy of the map every this many epochs, for the training animation.":
        "每隔這麼多個訓練週期保存一次映射圖，用於製作訓練過程動畫。",
    "Fixes the random numbers, so the same settings give the same result every "
    "time. Try another seed to check a result does not depend on luck.":
        "固定亂數，讓相同設定每次都得到相同結果。換一個種子試試，"
        "可確認結果不是靠運氣得來的。",
    "After training, group neighbouring nodes into a small number of behaviour "
    "types, each drawn as one outlined region of the map.":
        "訓練完成後，將相鄰節點歸併為少數幾種行為類型，每一類在映射圖上畫成一個圈起的區域。",
    "How the nodes are grouped: k-means (the default), Ward hierarchical "
    "clustering, or a Gaussian mixture model.":
        "節點的分群方式：k-means（預設）、Ward 階層分群，或高斯混合模型。",
    "The smallest and largest number of clusters to try. The best number in this "
    "range is picked automatically.":
        "要嘗試的最少與最多群集數。會自動從此範圍中選出最佳的群集數。",
    "Rarely needed. The defaults suit most data.": "很少需要調整。預設值適用於大多數資料。",

    # supervised projections that cannot be drawn out-of-fold
    "This build does not draw the out-of-fold panel for supervised UMAP, so the "
    "cross-validated score below is the only validation shown.":
        "此版本不會為監督式 UMAP 繪製折外（out-of-fold）圖，"
        "因此下方的交叉驗證分數是唯一呈現的驗證。",
    "There is no out-of-fold version of this panel: SLISEMAP places a point by "
    "finding the local model that explains it, which requires that point's own "
    "label, so a held-out point could only be placed by handing the method the "
    "answer. Treat every SLISEMAP figure as in-sample.":
        "此圖沒有折外版本：SLISEMAP 是藉由找出能解釋某個點的局部模型來放置該點，"
        "這需要用到該點自己的標籤；保留的點只能在把答案交給方法的情況下才能放置。"
        "請將所有 SLISEMAP 圖都視為樣本內（in-sample）結果。",

    # 6. compare
    "The method to run over a range of its settings.": "要在一系列參數設定下執行的方法。",
    "{method} is a supervised projection. Tick the acknowledgement under 'Which "
    "projections to run' on the Analysis page before using its settings.":
        "{method} 是監督式投影。請先在「分析」頁面「要執行哪些投影」之下勾選確認選項，"
        "再使用它的設定。",

    # 7. export
    "Where every figure, table and report is written. The folder is created if it "
    "does not exist yet.":
        "所有圖表、表格與報告的寫入位置。資料夾不存在時會自動建立。",
    "Picture files, for slides and for a quick look.": "圖片檔，適合用於簡報或快速瀏覽。",
    "Vector figures whose text stays editable, plus every figure in one "
    "SOMTrack_report.pdf.":
        "文字可編輯的向量圖，另附一份收錄所有圖表的 SOMTrack_report.pdf。",
    "Vector figures for Inkscape or Illustrator.": "供 Inkscape 或 Illustrator 使用的向量圖。",
    "A video of the map taking shape during training.": "映射圖在訓練過程中逐漸成形的影片。",
    "Every result table as a CSV file, and all of them together in one Excel "
    "workbook.":
        "每個結果表格各存成一個 CSV 檔，並將全部表格合併成一個 Excel 活頁簿。",
    "Size of the text in the figures. 7-9 pt suits most journals.":
        "圖中文字的大小。7–9 pt 適用於大多數期刊。",
    "Font used in the figures. Most journals ask for Arial or Helvetica.":
        "圖中使用的字型。大多數期刊要求 Arial 或 Helvetica。",
    "Dots per inch of the PNG files. 300 is enough on screen; 600 is the usual "
    "requirement for print.":
        "PNG 檔的每英吋點數。螢幕觀看 300 就足夠；印刷通常要求 600。",
    "Prints a short explanation under each figure. Untick it for clean figures to "
    "put in a paper.":
        "在每張圖下方加上簡短說明。若要放進論文的乾淨圖表，請取消勾選。",
    "In the one-map-per-group figures, a node holding only a few samples of that "
    "group is drawn see-through, so it does not look as important as a well-filled "
    "one.":
        "在「每組一張映射圖」的圖中，只含少數該組樣本的節點會畫成半透明，"
        "以免看起來和樣本多的節點一樣重要。",

    # ---- 3.2: revised track metrics, coordinate cleaning --------------------
    "Mean speed over all valid steps, pauses and detection jitter included; distance_rate and speed_moving_mean separate the two.":
        "所有有效步的平均速度，包含停頓與偵測抖動；distance_rate 與 speed_moving_mean 將兩者分開。",
    "SD of speed over all valid steps.": "所有有效步速度的標準差。",
    "Mean signed tangential acceleration; close to zero by construction, use accel_abs_mean.":
        "帶正負號切向加速度的平均；依定義接近零，請改用 accel_abs_mean。",
    "SD of the signed tangential acceleration.": "帶正負號切向加速度的標準差。",
    "Total distance over valid steps; grows with track duration.": "有效步的總距離；隨軌跡長短而增加。",
    "Distance per time": "單位時間移動距離",
    "Path length of moving steps per unit of valid recording time.": "移動步的路徑長度除以有效紀錄時間。",
    "Speed while moving": "移動時速度",
    "Mean speed over moving steps.": "移動步的平均速度。",
    "Speed SD while moving": "移動時速度標準差",
    "SD of speed over moving steps.": "移動步速度的標準差。",
    "Mean |acceleration|": "平均 |加速度|",
    "Mean unsigned change in speed between two steps, at least one of them moving.":
        "相鄰兩步（至少一步在移動）之間速度變化絕對值的平均。",
    "Mean signed turning rate between consecutive moving steps; near zero unless the animal circles.":
        "連續移動步之間帶正負號轉向速率的平均；除非動物繞圈，否則接近零。",
    "SD of the turning rate between consecutive moving steps.": "連續移動步之間轉向速率的標準差。",
    "Mean change in turning rate over three consecutive moving steps.": "三個連續移動步之間轉向速率變化的平均。",
    "SD of angular acceleration.": "角加速度的標準差。",
    "Mean |turn| per unit path over pairs of consecutive moving steps (curvature).":
        "連續兩個移動步的 |轉向| 除以其路徑長的平均（曲率）。",
    "Circular mean of moving-step headings.": "移動步行進方向的圓形平均。",
    "Mean resultant length of moving-step headings; 1 = perfectly straight bearing.":
        "移動步行進方向的平均合成向量長度；1 = 完全直線前進。",
    "Circular standard deviation of moving-step headings.": "移動步行進方向的圓形標準差。",
    "Mean |heading change| between consecutive moving steps.": "連續移動步之間 |行進方向變化| 的平均。",
    "Turn-angle SD": "轉向角標準差",
    "SD of the signed heading change between consecutive moving steps.": "連續移動步之間帶正負號方向變化的標準差。",
    "Bout structure": "游動段結構",
    "Bout displacement": "游動段位移",
    "Mean straight-line distance from the start to the end of a bout.": "游動段起點到終點直線距離的平均。",
    "Bout peak speed": "游動段峰值速度",
    "Mean of the highest step speed within each bout.": "每段游動中最高步速的平均。",
    "Large-bout displacement (P90)": "大型游動段位移（P90）",
    "90th percentile of bout displacement: how far the larger bouts carry the animal.":
        "游動段位移的第 90 百分位數：較大的游動段能把動物帶多遠。",
    "Large-bout peak speed (P90)": "大型游動段峰值速度（P90）",
    "90th percentile of the per-bout peak speed.": "每段峰值速度的第 90 百分位數。",
    "Inter-bout interval": "游動段間隔",
    "Median time from one bout start to the next, when no detection gap lies between them.":
        "相鄰兩段游動起點之間時間的中位數（兩者之間沒有偵測缺口時才計入）。",
    "Inter-bout interval CV": "游動段間隔變異係數",
    "Coefficient of variation of the inter-bout intervals.": "游動段間隔的變異係數。",
    "Inter-bout burstiness": "游動段間隔爆發性",
    "(SD - mean) / (SD + mean) of the inter-bout intervals; > 0 = bouts come in clusters.":
        "游動段間隔的 (SD - 平均) / (SD + 平均)；> 0 = 游動成串出現。",
    "Bout-to-bout reorientation": "段間轉向",
    "Mean |change in bout heading| from one bout to the next.": "相鄰兩段游動之間 |方向變化| 的平均。",
    "Reorientation bias": "段間轉向偏好",
    "(positive - negative) / all bout-to-bout reorientations; with y pointing down the image, positive = clockwise on screen.":
        "（正向 - 負向）/ 全部段間轉向；影像 y 軸向下時，正向 = 螢幕上順時針。",
    "Bout heading concentration R": "游動段方向集中度 R",
    "Mean resultant length of bout headings (start-to-end direction of each bout).":
        "游動段方向（每段起點到終點的方向）的平均合成向量長度。",
    "Turning-bout fraction": "轉向游動段比例",
    "Share of reorientations between clearly displacing bouts that exceed the turn threshold.":
        "明顯位移的游動段之間，段間轉向超過轉向門檻的比例。",
    "Turn chaining": "轉向連續性",
    "Of consecutive turn pairs, the share turning the same way; 0.5 = no chaining.":
        "連續兩次轉向中，朝同一方向的比例；0.5 = 沒有連續性。",
    "Turn laterality": "轉向側向性",
    "|turns one way - turns the other way| / turns, between clearly displacing bouts; 0 = balanced.":
        "明顯位移的游動段之間，|一側轉向數 - 另一側轉向數| / 轉向數；0 = 平衡。",
    "Lag at which <cos(delta heading)> between moving steps falls to 1/e.":
        "移動步之間 <cos(行進方向變化量)> 降至 1/e 時的時間延遲。",
    "Directional correlation time x speed while moving.": "方向相關時間 × 移動時速度。",
    "Mean pause duration, under its v1.2 name; same as mean_pause_duration.":
        "平均停頓時間，沿用 v1.2 名稱；與 mean_pause_duration 相同。",
    "SD of pause duration.": "停頓時間的標準差。",
    "Share of valid recording time spent in moving steps.": "有效紀錄時間中處於移動步的比例。",
    "Bout rate": "游動段頻率",
    "Bouts (runs of consecutive moving steps) per unit of valid recording time.":
        "每單位有效紀錄時間的游動段（連續移動步）數。",
    "Median halt between bouts": "段間停頓中位數",
    "Median duration of the pauses lying between two bouts, without a detection gap.":
        "位於兩段游動之間、且沒有偵測缺口的停頓時間中位數。",
    "Activity over time": "活動的時間變化",
    "Late vs early activity": "後段相對前段活動",
    "log((late + 0.005) / (early + 0.005)) of the fraction moving in the second vs first half of the recording.":
        "紀錄後半段與前半段移動比例的 log((後 + 0.005) / (前 + 0.005))。",
    "Activity variability over time": "活動的時間變異",
    "CV across time bins (activity_bin, 60 s by default) of moving distance per valid time.":
        "各時間區間（activity_bin，預設 60 秒）每單位有效時間移動距離的變異係數。",
    "Longest rest": "最長靜止",
    "Longest run of valid non-moving steps.": "連續有效非移動步的最長時間。",
    "Long-rest fraction": "長時間靜止比例",
    "Share of valid time spent in rests of at least long_rest_time (5 s by default).":
        "有效時間中處於長度至少 long_rest_time（預設 5 秒）的靜止的比例。",
    "Speed while moving, normalised by body length.": "以體長標準化的移動時速度。",
    "Position in the well": "孔內位置",
    "Time near the wall": "靠壁時間",
    "Share of in-well detections in the outer ring near the wall: by default the ring holding half the well area (r > 0.707 R); edge_width sets a ring of fixed width instead.":
        "孔內偵測點落在靠壁外環的比例：預設為占孔面積一半的外環（r > 0.707 R）；設定 edge_width 時改用固定寬度的外環。",
    "Wall share while moving": "移動時靠壁比例",
    "Share of moving steps whose midpoint lies in that outer ring.": "中點落在該外環的移動步比例。",
    "Time near the wall by chance": "隨機情況下的靠壁時間",
    "edge_frac of the same animal with each of its bouts turned by a random angle (bout-rotation null, mean of edge_null replicates); computed when edge_null > 0.":
        "同一隻動物的每個 bout 轉一個隨機角度後的 edge_frac（bout 旋轉虛無模型，edge_null 次重複的平均）；edge_null > 0 時才計算。",
    "Time near the wall beyond chance": "超出隨機的靠壁時間",
    "edge_frac minus edge_frac_null: time near the wall beyond what the animal's own swimming would give if it ignored the wall.":
        "edge_frac 減去 edge_frac_null：動物若不理會孔壁，以自己的游動方式會有的靠壁時間之外，多出來的靠壁時間。",
    "Mean distance from well centre": "與孔中心的平均距離",
    "Mean distance from the well centre, as a fraction of the well radius.": "與孔中心的平均距離，以孔半徑的比例表示。",
    "Centre entries": "進入中心次數",
    "Entries into the central disc (r < 0.5 R) per unit of valid time.": "每單位有效時間進入中央圓盤（r < 0.5 R）的次數。",
    "Well coverage": "孔覆蓋率",
    "Share of the well's grid cells visited at least once.": "孔內網格中至少到訪一次的比例。",
    "Mean axial angle (0-90 deg) between body axis and direction of travel over moving steps.":
        "移動步中體軸與行進方向之間軸向夾角（0-90 度）的平均。",
    "Resting body length": "靜止時體長",
    "Median major axis over resting frames.": "靜止影格中長軸的中位數。",
    "Resting body width": "靜止時體寬",
    "Median minor axis over resting frames.": "靜止影格中短軸的中位數。",
    "Resting body area": "靜止時體面積",
    "Median segmented area over resting frames.": "靜止影格中分割面積的中位數。",
    "Resting aspect ratio": "靜止時長寬比",
    "Median major / minor axis over resting frames.": "靜止影格中長軸 / 短軸的中位數。",
    "Resting intensity": "靜止時亮度",
    "Median mean intensity over resting frames.": "靜止影格中平均亮度的中位數。",
    "Resting intensity SD": "靜止時亮度標準差",
    "Median within-object intensity SD over resting frames.": "靜止影格中物件內亮度標準差的中位數。",
    "Tracking quality": "追蹤品質",
    "Despiked frames": "去尖峰影格",
    "Share of detections replaced as single-frame jumps.": "被判定為單幀跳動而替換的偵測點比例。",
    "Gap steps": "缺口步",
    "Share of steps dropped because they span a detection gap.": "因跨越偵測缺口而被捨棄的步比例。",
    "Detected fraction": "偵測比例",
    "Detections / frames of the recording (its first to last frame over all tracks).":
        "偵測點數 / 該紀錄的影格數（所有軌跡的第一到最後一個影格）。",
    "Off-well detections": "孔外偵測點",
    "Share of detections farther than 1.3 radii from the well centre.": "距孔中心超過 1.3 倍半徑的偵測點比例。",

    "Minimum detected fraction": "最低偵測比例",
    "Tracks detected in fewer frames of their recording than this share are left out. 0 keeps every track; 0.5 was used for larvae in wells.":
        "在所屬紀錄中被偵測到的影格比例低於此值的軌跡會被排除。0 保留所有軌跡；孔盤中的幼魚使用 0.5。",
    "Central fraction of ranked values kept when averaging the v1.2 metrics. 1.0 (the default) uses every value. The v1.2 setting, 0.6, keeps only resting jitter for an animal that moves less than a fifth of the time.":
        "計算 v1.2 指標平均時保留的排序後中央比例。1.0（預設）使用所有數值。v1.2 的設定 0.6，對移動時間不到五分之一的動物只會留下靜止時的抖動。",
    "Remove single-frame detection jumps": "移除單幀偵測跳動",
    "A detection that jumps away and returns within one frame (A to B to A) is replaced by interpolation. Real movement does not return to its starting point within two frames.":
        "偵測點在一幀內跳開又跳回（A 到 B 再回到 A）時，以內插取代。真實的移動不會在兩幀內回到起點。",
    "Never take a step across a detection gap": "不跨越偵測缺口計算步",
    "Positions on both sides of a missed frame are kept, but the jump between them is not used as a step, so a gap never becomes a movement, a turn or part of a bout.":
        "缺幀兩側的位置都保留，但兩者之間的跳躍不當作一步，因此缺口不會變成移動、轉向或游動段的一部分。",
    "Detect the movement threshold from the data": "由資料判定移動門檻",
    "The threshold is the smallest step from which consecutive steps keep their direction (detection flicker reverses, real travel does not). Off: a fixed 1.5 pixel step, as in v1.2.":
        "門檻為連續步開始維持方向的最小步長（偵測抖動會反向，真實移動不會）。關閉時：與 v1.2 相同，固定 1.5 像素。",
    "One animal per circular well": "每個圓形孔一隻動物",
    "Locates each well from the tracks of its recording and adds the position-in-the-well metrics: time near the wall, centre entries and coverage.":
        "從同一紀錄的軌跡定位每個孔，並加入孔內位置指標：靠壁時間、進入中心次數與覆蓋率。",
    "half the well area": "孔面積的一半",
    "length unit": "長度單位",
    "body lengths": "個體長",
    "body length": "體長",
    "How far from the wall counts as near the wall for time near the wall (edge_frac), measured inward from the radius the animals' centres reach. 0 keeps the ring that holds half the well area. Larval zebrafish are steered by the wall out to about one body length in 16-mm and 35-mm wells alike, so a width of one body length compares plates of different sizes.":
        "靠壁時間（edge_frac）中，離孔壁多近算是靠壁，從動物中心點所及的半徑向內量。0 表示沿用占孔面積一半的外環。斑馬魚幼魚在 16 mm 與 35 mm 孔中，受孔壁引導的範圍都約為一個體長，因此用一個體長的寬度，可以比較不同大小的孔盤。",
    "Body length in the length unit; needed when the width is given in body lengths.":
        "以長度單位表示的體長；寬度以體長表示時必須設定。",
    "Wall zone width": "靠壁區寬度",
    "off": "關閉",
    "slides along the wall": "沿孔壁滑動",
    "bounces off the wall": "從孔壁反彈",
    "Copies of each animal that keep its bouts but turn each one by a random angle, so they ignore the wall. Their time near the wall is the chance level (edge_frac_null), and edge_frac_excess is the animal's time beyond it. 20 copies are enough; 0 switches it off. The second box says what a copy does when a step would take it out of the well.":
        "每隻動物的複本保留牠的 bout，但每個 bout 轉一個隨機角度，因此不理會孔壁。複本的靠壁時間就是機率水準（edge_frac_null），edge_frac_excess 是動物超出它的時間。20 個複本就足夠；0 表示關閉。第二個選項設定複本的一步會離開孔時怎麼處理。",
    "copies; a step out of the well": "個複本；離開孔的一步",
    "The wall zone width is in body lengths: set the body length, or give the width in the length unit.":
        "靠壁區寬度以體長表示：請設定體長，或改用長度單位表示寬度。",
    # ---- 3.3 ------------------------------------------------------------
    "Coordinates":
        "座標",
    "Feature matrix":
        "特徵矩陣",
    "The input data were used as loaded: no step changed a value or removed a detection, a sample or a metric.":
        "輸入資料依載入原樣使用：沒有任何步驟改變數值，或移除偵測點、樣本或指標。",
    "The input data were processed before the analysis: {n} step(s) changed values or removed data. Every step is listed below, so the results describe the processed data, not the raw input.":
        "輸入資料在分析前經過處理：共 {n} 個步驟改變了數值或移除了資料。以下逐一列出每個步驟；結果描述的是處理後的資料，而非原始輸入。",
    "{stage}, {step}: {detail}":
        "{stage}，{step}：{detail}",
    "Not applied, {stage}, {step}: {detail}":
        "未套用，{stage}，{step}：{detail}",
    "How the input data were processed":
        "輸入資料的處理方式",
    "processing record":
        "處理紀錄",
    "Metrics read from a table":
        "由表格讀入的指標",
    "The metrics were read from a table, so any cleaning done when that table was made is not known to this program.":
        "指標由表格讀入，因此製作該表格時做過哪些清理，本程式無從得知。",
    "Despiking":
        "消除抖動（單幀跳點）",
    "{n} single-frame jumps (a detection that leaves and returns in the next frame) were replaced by interpolation between the neighbouring frames: {pct:.2%} of {total} detections.":
        "{n} 個單幀跳點（偵測點跳離後於下一幀即返回）以前後幀內插取代，佔 {total} 個偵測點的 {pct:.2%}。",
    "Switched off: every detection was used as recorded.":
        "已關閉：所有偵測點依記錄原樣使用。",
    "Detection gaps":
        "偵測中斷",
    "{n} steps that span a detection gap were not used for speeds, turns or bouts: {pct:.2%} of {total} steps.":
        "{n} 個跨越偵測中斷的步未用於計算速度、轉向或運動段，佔 {total} 步的 {pct:.2%}。",
    "Switched off: a step across a detection gap was measured as if the frames were consecutive.":
        "已關閉：跨越偵測中斷的步視為連續幀計算。",
    "Smoothing":
        "平滑化",
    "Coordinates were smoothed with a Savitzky-Golay filter over {w} frames.":
        "座標以 {w} 幀的 Savitzky-Golay 濾波器平滑化。",
    "Coordinates of {k} of {total} tracks were smoothed with a Savitzky-Golay filter over {w} frames; the {rest} tracks no longer than the window were used as recorded.":
        "{total} 條軌跡中有 {k} 條的座標以 {w} 幀的 Savitzky-Golay 濾波器平滑化；其餘 {rest} 條軌跡不長於視窗，保留原始座標。",
    "A smoothing window of {w} frames was set, but smoothing needs at least 5 frames, so the coordinates were used as recorded.":
        "平滑視窗設為 {w} 幀，但平滑化至少需要 5 幀，因此座標維持原始紀錄。",
    "Switched on (a window of {w} frames), but no track was longer than the window, so none was smoothed.":
        "已開啟（視窗 {w} 幀），但沒有任何軌跡長於視窗，因此沒有軌跡被平滑化。",
    "Trimmed statistics":
        "截尾統計",
    "Speed and angle statistics kept only the central {pct:.0%} of the values of each track.":
        "速度與角度統計只保留每條軌跡中央 {pct:.0%} 的數值。",
    "Image edge":
        "影像邊緣",
    "{n} detections within {m:g} pixels of the image edge were removed.":
        "已移除距影像邊緣 {m:g} 像素以內的 {n} 個偵測點。",
    "An edge margin of {m:g} pixels was set, but the image width and height were not given, so no detection was removed.":
        "邊緣排除距離設為 {m:g} 像素，但未提供影像寬度與高度，因此沒有移除任何偵測點。",
    "Switched on, but no detection lay within {m:g} pixels of the image edge.":
        "已開啟，但沒有偵測點位於距影像邊緣 {m:g} 像素以內。",
    "Well centres":
        "孔中心",
    "{n} of {total} animals did not cover their well and lay too far from the plate layout, so their well centre is the midpoint of their own path, which can lie near the wall. Their position-in-the-well metrics may be wrong; they are marked 'own midpoint' in the column well_centre_source of the feature table. Of the remaining centres, {lat} came from the plate layout and {own} from the animals' own paths.":
        "{total} 隻動物中有 {n} 隻沒有走遍所在的孔，且離孔格太遠，因此牠們的孔中心取自各自路徑的中點，這個點可能落在孔壁附近。這些動物的孔內位置指標可能有誤；牠們在特徵表的 well_centre_source 欄標為「own midpoint」。其餘的孔中心中，{lat} 個取自孔格，{own} 個取自動物自己的路徑。",
    "{n} of {total} animals did not cover their well, so their well centre was taken from the plate layout of the other wells ('lattice' in the column well_centre_source of the feature table). The remaining centres ({own}) came from the animals' own paths.":
        "{total} 隻動物中有 {n} 隻沒有走遍所在的孔，因此孔中心取自由其他孔建立的孔格（特徵表 well_centre_source 欄標為「lattice」）。其餘 {own} 個孔中心取自動物自己的路徑。",
    "Every one of the {total} animals covered its well, so each well centre was the midpoint of the animal's own path.":
        "{total} 隻動物都走遍了所在的孔，因此每個孔中心都是該動物自己路徑的中點。",
    "Wall zone":
        "靠壁區",
    "Time near the wall counted the outer ring that holds half the well area (beyond 0.707 of the radius the animals' centres reached).":
        "靠壁時間計算的是占孔面積一半的外環（動物中心點所及半徑的 0.707 以外）。",
    "{w:g} body lengths":
        "{w:g} 個體長",
    "{w:g} {unit}":
        "{w:g} {unit}",
    "Time near the wall counted an outer ring {width} wide, measured inward from the radius the animals' centres reached, instead of the ring holding half the well area.":
        "靠壁時間計算的外環寬度為 {width}，從動物中心點所及的半徑向內量，而不是占孔面積一半的外環。",
    "A body length was taken as {bl:.3g} {unit}, so the ring was {length:.3g} {unit} wide.":
        "體長以 {bl:.3g} {unit} 計，所以外環寬 {length:.3g} {unit}。",
    "Its inner edge lay at {lo:.2f} of that radius, so the inner disc held {alo:.0%} of the well area.":
        "外環內緣位於該半徑的 {lo:.2f}，因此內圈占孔面積的 {alo:.0%}。",
    "Wells differed in size: its inner edge lay at {lo:.2f}-{hi:.2f} of the radius, so the inner disc held {alo:.0%}-{ahi:.0%} of the well area.":
        "各孔大小不同：外環內緣位於半徑的 {lo:.2f}-{hi:.2f}，因此內圈占孔面積的 {alo:.0%}-{ahi:.0%}。",
    "In at least one well the ring covered the whole well, so edge_frac is 1 there.":
        "至少有一個孔的外環涵蓋整個孔，那裡的 edge_frac 為 1。",
    "Wall-zone chance level":
        "靠壁區的機率水準",
    "slid along the wall":
        "沿孔壁滑動",
    "bounced off the wall":
        "從孔壁反彈",
    "Each animal was compared with {n} copies of itself that kept its bouts but turned each bout by a random angle (seed {seed}); a step that would have left the well {rule}. Their mean time in the same ring is edge_frac_null, and edge_frac_excess = edge_frac - edge_frac_null.":
        "每隻動物都與自己的 {n} 個複本比較：複本保留牠的 bout，但每個 bout 轉一個隨機角度（亂數種子 {seed}）；會離開孔的一步改為{rule}。複本在同一外環的平均時間為 edge_frac_null，edge_frac_excess = edge_frac - edge_frac_null。",
    "Tracks dropped":
        "移除的軌跡",
    "{n} of {total} tracks were dropped: {short} with fewer than {min_spots} detections, and {low} detected in less than {frac:.0%} of the frames of their recording.":
        "{total} 條軌跡中移除了 {n} 條：{short} 條的偵測點少於 {min_spots} 個，{low} 條的偵測幀數不到所屬紀錄的 {frac:.0%}。",
    "v1.2 columns that cannot be interpreted":
        "無法解讀的 v1.2 欄位",
    "Not applied: the metrics were computed by this program, which calculates angles and accelerations correctly.":
        "未套用：指標由本程式計算，角度與加速度皆以正確方式求得。",
    "Dropped {n} column(s) of the v1.2 macro table that cannot be read as behaviour: {why}.":
        "移除 v1.2 巨集表格中 {n} 個無法解讀為行為的欄位：{why}。",
    "{name} ({reason})":
        "{name}（{reason}）",
    "linear mean of a circular heading":
        "以線性平均計算的環形方向角",
    "linear SD of a circular heading":
        "以線性標準差計算的環形方向角",
    "linear mean of an axial body angle":
        "以線性平均計算的軸向體角",
    "linear SD of an axial body angle":
        "以線性標準差計算的軸向體角",
    "signed mean acceleration, close to zero by construction":
        "帶正負號的平均加速度，依定義接近零",
    "signed mean angular acceleration, close to zero by construction":
        "帶正負號的平均角加速度，依定義接近零",
    "linear mean of the body axis across its 180 deg ambiguity":
        "跨越 180 度不確定性的體軸線性平均",
    "linear SD of the body axis across its 180 deg ambiguity":
        "跨越 180 度不確定性的體軸線性標準差",
    "None of the selected columns is on the list.":
        "所選欄位都不在清單上。",
    "Empty metrics":
        "全空指標",
    "Log transform":
        "對數轉換",
    "{n} metric(s) with skewness above {thr:g} were replaced by log10(x + c), c being half the smallest positive value: {names}. Component planes and codebook tables are shown back in original units.":
        "偏態大於 {thr:g} 的 {n} 個指標改以 log10(x + c) 取代（c 為最小正值的一半）：{names}。成分平面圖與碼簿表格仍換回原始單位呈現。",
    "No metric was skewed above {thr:g}; nothing was transformed.":
        "沒有指標的偏態大於 {thr:g}；未做任何轉換。",
    "Centring within batches":
        "批次內置中",
    "Each metric was centred within each level of '{col}' ({k} levels): the level's mean was subtracted and the overall mean added back, so batches line up before the map is trained.":
        "每個指標在「{col}」的各層級內置中（共 {k} 個層級）：減去該層級平均，再加回整體平均，使各批次在訓練圖譜前對齊。",
    "In {n} level(s) of '{col}' every sample belongs to one group ({levels}). Centring there removes that group's difference from the others; compare groups only within levels that hold several groups.":
        "「{col}」中有 {n} 個層級的樣本全屬同一組（{levels}）。在這些層級置中會抹去該組與其他組的差異；請只在包含多組的層級內比較組別。",
    "{n} level(s) of '{col}' hold a single sample, which centring sets to the overall mean.":
        "「{col}」中有 {n} 個層級只有一個樣本，置中後該樣本等於整體平均。",
    "Column '{col}' for centring was not found in the table.":
        "表格中找不到用於置中的欄位「{col}」。",
    "Winsorising":
        "縮尾處理",
    "{base} {n} value(s) were clipped.":
        "{base}共截去 {n} 個數值。",
    "Constant metrics":
        "常數指標",
    "Collinear metrics":
        "高度共線的指標",
    "Feature weights":
        "指標權重",
    "Every metric was standardised to mean 0 and SD 1 (z-score).":
        "每個指標標準化為平均 0、標準差 1（z 分數）。",
    "Every metric was rescaled to the 0-1 range of its own minimum and maximum.":
        "每個指標依自身最小值與最大值縮放到 0–1。",
    "Every metric was centred on its median and divided by its interquartile range.":
        "每個指標減去中位數，再除以四分位距。",
    "Every metric was replaced by its rank, rescaled to 0-1.":
        "每個指標以其秩取代，並縮放到 0–1。",
    "Settings were scored by trustworthiness (10 neighbours); of those within 1% of the best, the one with the fewest nodes, then the lowest topographic error, was taken. Quantisation error was not used, because it falls whenever nodes are added.":
        "各設定以可信度（trustworthiness，10 個鄰居）評分；在與最佳值相差 1% 以內的設定中，選節點最少者，其次選拓撲誤差最低者。未使用量化誤差，因為節點增加時它必然下降。",
    "With {n} samples, trustworthiness was estimated on the same fixed random subsample of {m} samples for every setting.":
        "樣本數為 {n}，因此每個設定的可信度都以同一組固定隨機抽出的 {m} 個樣本估計。",
    "Trustworthiness and continuity were estimated on a fixed random subsample of {m} of the {n} samples, because the exact computation needs memory that grows with the square of the sample count.":
        "可信度與連續性是從 {n} 個樣本中固定隨機抽出 {m} 個來估計，因為精確計算所需的記憶體會隨樣本數的平方增加。",
    "The design allows too few distinct arrangements of the labels for this test to reach p < 0.05 (the smallest attainable p is {p:.3f}), so the result cannot show whether the groups differ. Add independent replicates, or report effect sizes without a test.":
        "此設計允許的標籤排列方式太少，檢定無法達到 p < 0.05（可得的最小 p 值為 {p:.3f}），因此結果無法說明組別是否不同。請增加獨立重複，或只報告效應量而不做檢定。",
    "Optional transforms (listed in the processing record)":
        "選用的轉換（列入處理紀錄）",
    "Log-transform skewed metrics":
        "對偏態指標取對數",
    "Replaces a metric that is never negative and strongly right-skewed (bout counts, durations, distances) by log10(x + c), c being half its smallest positive value, so a few very active animals do not set the scale. Component planes are shown back in original units.":
        "將從不為負且強烈右偏的指標（運動段次數、持續時間、距離）以 log10(x + c) 取代，c 為其最小正值的一半，避免少數特別活躍的動物決定尺度。成分平面圖仍換回原始單位呈現。",
    "Skewness above":
        "偏態大於",
    "Only metrics more skewed than this are transformed.":
        "只轉換偏態大於此值的指標。",
    "Centre within":
        "在此欄內置中",
    "Subtract the mean of each level of this column (for example the clutch or the day of recording) and add the overall mean back, so batches line up. Use it only when every level holds several groups: in a level with one group, centring removes that group's difference.":
        "減去此欄各層級（例如同一批卵或同一記錄日）的平均，再加回整體平均，使各批次對齊。只在每個層級都包含多個組別時使用：若某層級只有一組，置中會抹去該組的差異。",
    "Drop v1.2 columns that cannot be interpreted":
        "移除無法解讀的 v1.2 欄位",
    "For tables made by the v1.2 ImageJ macro: drops the linear means of circular angles and the signed means that are zero by construction (avg_AngleT, std_AngleT, avg_AngleP, std_AngleP, avg_acce, avg_angacc, avg_drift, std_drift). Metrics computed by this program are not affected.":
        "適用於 v1.2 ImageJ 巨集產生的表格：移除以線性方式平均的環形角度，以及依定義接近零的帶號平均（avg_AngleT、std_AngleT、avg_AngleP、std_AngleP、avg_acce、avg_angacc、avg_drift、std_drift）。本程式計算的指標不受影響。",
    "Already done to the coordinates":
        "已對座標做的處理",
    "Cleaning applied when the metrics were computed from the tracks, on page 2. It is listed again in the report and the exported tables.":
        "在第 2 頁由軌跡計算指標時套用的清理。報告與匯出表格中會再次列出。",
    "Off":
        "關閉",
    "{col} (replicate)":
        "{col}（重複）",
    "No cleaning step changed the coordinates.":
        "沒有任何清理步驟改變座標。",
    "Processing record":
        "處理紀錄",
    "Every step that changed a value or removed data before the analysis, with how much it changed, and the optional steps that were switched off.":
        "分析前每個改變數值或移除資料的步驟及其影響程度，以及已關閉的選用步驟。",
    "See the Processing record tab.":
        "詳見「處理紀錄」分頁。",
    "Input data were processed.":
        "輸入資料已經過處理。",
    "stage":
        "階段",
    "step":
        "步驟",
    "applied":
        "已套用",
    "what was done":
        "處理內容",
    "yes":
        "是",
    "no":
        "否",
    "Switched on, but no single-frame jump was found in {total} detections.":
        "已開啟，但在 {total} 個偵測點中未發現單幀跳點。",
    "Switched on, but no step spanned a detection gap.":
        "已開啟，但沒有任何步跨越偵測中斷。",
    "{n} of {total} tracks were dropped because they had fewer than {min_spots} detections.":
        "{total} 條軌跡中移除了 {n} 條，因為偵測點少於 {min_spots} 個。",
}

# Short words that translate differently depending on where they appear.  In
# every one of these the English word is also a configuration value, so the
# translation carries it in parentheses: what the user reads can be matched to
# what the methods section and analysis_config.json record.
CONTEXTS: dict[str, dict[str, str]] = {
    # parameter choices from the projection registry, and the distance setting
    "choice": {
        "euclidean": "歐氏距離（euclidean）",
        "correlation": "相關距離（correlation）",
        "cityblock": "曼哈頓距離（cityblock）",
        "manhattan": "曼哈頓距離（manhattan）",
        "cosine": "餘弦距離（cosine）",
        "classical": "古典尺度法（classical）",
        "smacof": "SMACOF 迭代法（smacof）",
        "pca": "由 PCA 起始（pca）",
        "random": "隨機（random）",
        "rbf": "徑向基底函數（rbf）",
        "poly": "多項式（poly）",
        "sigmoid": "S 型函數（sigmoid）",
    },
    "scaler": {
        "zscore": "z 分數標準化（zscore）",
        "minmax": "最小-最大縮放（minmax）",
        "robust": "穩健縮放（robust）",
        "rank": "秩轉換（rank）",
        "none": "不縮放（none）",
    },
    "nan_policy": {
        "impute_median": "以中位數填補（impute_median）",
        "drop_sample": "移除含缺失值的樣本（drop_sample）",
        "drop_feature": "移除含缺失值的指標（drop_feature）",
    },
    "som_algorithm": {
        "batch": "批次（batch）",
        "supervised": "監督式（supervised）",
        "relevance": "相關性學習（relevance）",
        "online": "線上逐筆（online）",
        "growing": "成長型（growing）",
    },
    "lattice": {
        "hex": "六角形（hex）",
        "rect": "矩形（rect）",
    },
    "som_init": {
        "pca": "PCA（pca）",
        "sample": "從樣本抽取（sample）",
        "random": "隨機（random）",
    },
    "node_cluster": {
        "kmeans": "k-means 分群（kmeans）",
        "ward": "Ward 階層分群（ward）",
        "gmm": "高斯混合模型（gmm）",
    },
    "palette": {
        "somtrack": "somtrack（Okabe-Ito 色盲友善）",
        "tab10": "tab10",
        "legacy_hsb": "legacy_hsb（v1.2 色相環）",
    },
    "metric_preset": {
        "All": "全部",
        "Recommended": "建議組合",
        "v1.2 legacy set": "v1.2 舊版指標組",
        "Kinematics only": "僅運動學",
        "None": "全不選",
    },
    "theme": {
        "Follow the system": "跟隨系統設定",
        "Light": "淺色",
        "Dark": "深色",
    },
}

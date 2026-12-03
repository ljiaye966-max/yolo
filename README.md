# 鍩轰簬 YOLO 鐨勫伐鍦板畨鍏ㄧ敓浜ф櫤鑳界洃鎺х郴缁?

杩欐槸涓€涓敤浜庤绋嬫暀瀛﹀拰宸ョ▼鍘熷瀷楠岃瘉鐨?PPE 鐩戞帶绯荤粺銆傜郴缁熺殑杈撳嚭缁熶竴绉颁负鈥滅枒浼艰繚瑙勨€濓紝涓嶆槸瀵圭幇鍦哄畨鍏ㄨ繚瑙勭殑鏈€缁堣瀹氾紱妯″瀷璇姤銆佹紡鎶ュ拰鎽勫儚澶村亸宸兘闇€瑕佷汉宸ュ鏍搞€?

## 蹇€熷紑濮?

椤圭洰浣跨敤鐢ㄦ埛鎻愪緵鐨?Python 瑙ｉ噴鍣細

```powershell
D:\Program Files\Anaconda\envs\py310_env\python.exe -m pip install -r requirements.txt
D:\Program Files\Anaconda\envs\py310_env\python.exe scripts\download_datasets.py --dataset construction_ppe
D:\Program Files\Anaconda\envs\py310_env\python.exe scripts\convert_dataset.py
D:\Program Files\Anaconda\envs\py310_env\python.exe scripts\validate_dataset.py
D:\Program Files\Anaconda\envs\py310_env\python.exe scripts\train_model.py --smoke-test --confirm
D:\Program Files\Anaconda\envs\py310_env\python.exe -m streamlit run web\app.py
```

鍚姩缃戦〉鍚庯紝椤甸潰鍖呭惈鈥滃浘鐗囨娴嬧€濆拰鈥滄憚鍍忓ご鐩戞帶鈥濅袱涓叆鍙ｃ€傚浘鐗囨娴嬪姛鑳戒繚鎸佷笉鍙橈紱鍦ㄢ€滄憚鍍忓ご鐩戞帶鈥濅腑鐐瑰嚮鍚姩鎸夐挳骞跺厑璁告祻瑙堝櫒璁块棶鎽勫儚澶达紝鍗冲彲鏌ョ湅瀹炴椂妫€娴嬫銆傛憚鍍忓ご浜嬩欢鎸夎繛缁抚瑙勫垯鍐欏叆鍘嗗彶浜嬩欢锛屽苟灏嗚Е鍙戜簨浠剁殑鐢婚潰淇濆瓨鍒?`runs/camera_events`銆?

鎽勫儚澶存ā寮忎娇鐢ㄦ祻瑙堝櫒 WebRTC銆備娇鐢?`localhost` 璁块棶鏃跺彲浠ョ洿鎺ョ敵璇锋憚鍍忓ご鏉冮檺锛涘鏋滀粠鍏朵粬鐢佃剳璁块棶锛岄渶瑕侀€氳繃 HTTPS 鎻愪緵椤甸潰锛屽惁鍒欐祻瑙堝櫒閫氬父浼氱姝㈡憚鍍忓ご璁块棶銆傛憚鍍忓ご鎺ㄧ悊榛樿浣跨敤 `model.camera_imgsz: 640`锛屽浘鐗囨娴嬩娇鐢?`model.inference_imgsz: 960`锛屽彲鍦?`configs/default.yaml` 涓皟鏁淬€?

榛樿璁粌鑴氭湰涓嶄細鏇跨敤鎴峰惎鍔ㄦ寮忚缁冦€傚畬鎴愭暟鎹牎楠屽苟纭鏁版嵁銆佹ā鍨嬨€乪pochs銆乨evice 鍚庯紝鍐嶈繍琛岋細

```powershell
D:\Program Files\Anaconda\envs\py310_env\python.exe scripts\train_model.py --epochs 100 --device 0 --confirm
```

濡傛灉瀹樻柟棰勮缁冩潈閲嶆垨鏁版嵁闆嗕笅杞戒笉鎴愬姛锛岃剼鏈細淇濈暀鍙鐜扮殑涓嬭浇 URL銆侀敊璇棩蹇楀拰妫€鏌ユ竻鍗曪紝涓嶄細鍒犻櫎 `datasets/raw` 涓殑鍘熷鏂囦欢銆?

濡傞渶琛ュ厖瀹夊叏甯?鏈埓瀹夊叏甯芥牱鏈紝鍙厛灏?Voxel51 hard-hat-detection 鍥剧墖鍜?`samples.json` 鏀惧叆
`datasets/raw/voxel51_hardhat`锛屽皢 SHWD 瀹樻柟 `VOC2028.zip` 鏀惧叆 `datasets/raw/shwd`锛屽啀杩愯锛?

```powershell
& "D:\Program Files\Anaconda\envs\py310_env\python.exe" scripts\prepare_augmented_dataset.py
```

璇ヨ剼鏈細淇濈暀鍘?Construction-PPE 鏁版嵁锛岀粺涓€杞崲 `person/helmet/vest/no_helmet`锛屽苟鐢熸垚
`datasets/processed_augmented/data.yaml`銆係HWD 鐨?`hat/person` 鍜?Voxel51 鐨?`helmet/head` 鏄犲皠浼氬啓鍏?
`datasets/reports/augmented/conversion_summary.json`锛涙病鏈夋槑纭爣娉ㄧ殑 vest 涓嶄細琚弽鍚戜吉閫犮€?

璁粌鍏ュ彛榛樿閲囩敤绂荤嚎绋虫€侀厤缃細鏈湴 `yolo11n.pt`銆佹湰鍦?`data.yaml`銆乣amp=false`銆乣plots=false`銆乣workers=0`銆傝繖鏍疯缁冨紑濮嬪悗鏂綉涓嶄細瑙﹀彂 AMP 妫€鏌ユ潈閲嶆垨瀛椾綋涓嬭浇锛屼篃鑳借閬?Windows 澶氳繘绋?OpenMP 鍐茬獊銆?

## 椤圭洰缁撴瀯

```text
configs/       榛樿閰嶇疆鍜岃缁冨弬鏁?
core/          璺緞銆佹暟鎹ā鍨嬪拰瀹夊叏杈圭晫
services/      鏁版嵁闆嗐€佽缁冦€佹帹鐞嗐€佽鍒欍€佷簨浠躲€佹姤鍛婂拰 LLM 鏈嶅姟
scripts/       涓嬭浇銆佽浆鎹€佹牎楠屻€佽缁冦€佽瘎浼般€佹帹鐞嗗拰鎶ュ憡鍛戒护
web/           Streamlit 鍙鍖栭〉闈?
tests/         涓嶄緷璧栨ā鍨嬫潈閲嶇殑鍗曞厓娴嬭瘯
datasets/      raw 鍘熷鏁版嵁銆乸rocessed 缁熶竴 YOLO 鏁版嵁鍜?reports
runs/          璁粌/璇勪及杈撳嚭
```

## 绫诲埆鍜屾暟鎹娇鐢ㄥ師鍒?

缁熶竴璁粌绫诲埆鏄?`person`銆乣helmet`銆乣vest`銆乣no_helmet`銆俙no_helmet` 鍙粠鍘熷鏁版嵁鏄庣‘鏍囨敞浜嗙己澶卞畨鍏ㄥ附鐨勬爣绛捐浆鎹紝涓嶈兘鍥犱负妯″瀷娌℃湁妫€娴嬪埌 `helmet` 灏卞弽鍚戜吉閫犺繖涓爣绛俱€傛病鏈?PPE 鏍囨敞鐨勬伓鍔ｅぉ姘旀暟鎹彧鐢ㄤ簬椴佹鎬ф祴璇曟垨鍥惧儚澧炲己瀹為獙銆?

鏁版嵁闆嗘潵婧愬拰璁稿彲璇佷細鍐欏叆 `datasets/manifest.json`銆備娇鐢ㄥ墠浠嶉渶鎸夊師濮嬮」鐩〉闈㈡牳瀵硅鍙瘉銆佷笅杞芥潈闄愬拰寮曠敤瑕佹眰銆?

## 瀹夊叏杈圭晫

- 瑙勫垯寮曟搸鍙骇鐢?`suspected_violation`锛屽苟鍐欏叆 `needs_human_review` 鐘舵€併€?
- 涓嶅仛浜鸿劯銆佽韩浠姐€佹儏缁€佸Э鎬佹垨浜嬫晠鍘熷洜鎺ㄦ柇銆?
- API Key 鍙粠鐜鍙橀噺璇诲彇锛屾棩蹇椾笉浼氭墦鍗?Key銆?
- Agent 宸ュ叿绂佹鍒犻櫎鍘熷鏁版嵁銆佽鐩栧師濮嬫爣娉ㄣ€佽嚜鍔ㄥ彂甯冨憡璀︽垨鎵ц鏈‘璁ょ殑姝ｅ紡璁粌銆?

## 开发分支（dev）

- `dev` 为日常开发分支，`main` 保持可运行；发布前将 `dev` 合入 `main`。
- 本地调试使用开发配置覆盖默认值：

```powershell
python.exe -m streamlit run web\app.py -- --config configs/dev.yaml
```

- `configs/dev.yaml` 只放开发期差异项，公共参数仍以 `configs/default.yaml` 为准。
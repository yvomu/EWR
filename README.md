# EWR 桌球策略 EV 專案

這個專案用有逐拍標註的桌球比賽資料，估計一組策略 `(A, C)` 的期望勝率 EV。

核心想法：

```text
EV(A, C) = E_{A_context|A}[ sum_B P(B | A, A_context) * P(win | A, A_context, B, C) ]
```

- `A`：當前策略起點，例如 `A1_actionId`，或 `A1_actionId + A1_spinId`
- `B`：對手下一拍行為，由 Markov model 估計 `P(B | A, context)`
- `C`：我方候選回擊策略


專案支援三種實驗視角：

| experiment | 說明 | Markov 的 next_player | XGB player 欄位 |
|---|---|---|---|
| `global` | 不看球員，只看策略與情境 | 相對 A 的角色，`0=same player`, `1=opponent` | 不使用 playerId |
| `self_player` | 看策略使用者 | 相對 A 的角色 | `A1_playerId` |
| `opponent` | 看對手 | 真實 `B1_playerId` | `B1_playerId` |

支援三個 phase：

| phase | 策略定義 |
|---|---|
| `front3` | 發球前三拍，shot1=A, shot2=B, shot3=C |
| `receive` | 接發球前三拍，shot2=A, shot3=B, shot4=C |
| `late` | 相持後段，取最後四拍中的 `L4>L3>L2` 與 `L3>L2>L1` |

支援兩種策略粒度：

| feature_type | key columns |
|---|---|
| `action` | `A1_actionId`, `C_actionId` |
| `action_spin` | `A1_actionId`, `A1_spinId`, `C_actionId`, `C_spinId` |

## 環境安裝

安裝套件：

```bash
pip install -r requirements.txt
```

## 快速流程

以下以 `global`、`late`、`action` 為例。

1. 準備資料

```bash
python -m src.pipelines.prepare_data \
  --input data/data_playerencorder.csv \
  --out-dir artifacts/global/prepared \
  --test-ratio 0.2 \
  --seed 42 \
  --experiment global
```

2. 訓練 Markov model

```bash
python -m src.models.markov.train \
  --artifacts_dir artifacts/global \
  --experiment global
```

3. 訓練 XGB scoring model

```bash
python -m src.models.xgb.train \
  --artifacts_dir artifacts/global \
  --experiment global
```

4. 計算 EV

```bash
python -u src/ev/compute_ev.py \
  --artifacts_dir artifacts/global \
  --experiment global \
  --phase late \
  --feature_type action \
  --candidate_mode full_c
```

5. 評估 EV

```bash
python src/ev/evaluate_ev.py \
  --artifacts_dir artifacts/global \
  --experiment global \
  --phase late \
  --feature_type action \
  --candidate_mode full_c
```
## 資料與模型檔案

由於原始資料、處理後資料及模型檔案容量較大，且可能包含非公開資料，因此以下資料夾不納入 Git repository：

- `data/`：原始逐拍資料與選手 ID mapping
- `artifacts/`：prepared dataset、訓練模型、EV 計算結果與評估結果(不一定要放進專案，這些都是由程式碼生成的資料)

這些檔案統一存放於團隊的 Google Drive，僅授權存取。

### 取得資料
1. 下載 `data/` 與 `artifacts/`。
2. 將兩個資料夾放在 repository 根目錄。

完成後的目錄應如下：

```text
EWR/
├── data/
│   ├── data_playerencorder.csv
│   └── player_id_mapping.csv
├── artifacts/
│   ├── global/
│   │   ├── prepared/
│   │   ├── models/
│   │   └── ev/
│   └── ...
├── src/
├── README.md
└── requirements.txt
```

## 入口腳本參數與輸出

### `src.pipelines.prepare_data`

用途：從原始逐拍資料建立 Markov 訓練資料與 XGB scoring 訓練資料。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--input` | `data/data_playerencorder.csv` | 原始逐拍 CSV |
| `--out-dir` | `artifacts/prepared` | prepared pkl 輸出資料夾 |
| `--test-ratio` | `0.2` | 依 rally 切出的 test 比例 |
| `--seed` | `42` | 隨機種子 |
| `--experiment` | `global` | `global`, `self_player`, `opponent` |

輸出到 `{out-dir}`：

| 檔名 | 說明 |
|---|---|
| `markov_front3_train.pkl` | front3 Markov train pairs |
| `markov_front3_test.pkl` | front3 Markov test pairs |
| `markov_receive_train.pkl` | receive Markov train pairs |
| `markov_receive_test.pkl` | receive Markov test pairs |
| `markov_late_train.pkl` | late Markov train pairs |
| `markov_late_test.pkl` | late Markov test pairs |
| `scoring_train.pkl` | XGB scoring train dataset |
| `scoring_test.pkl` | XGB scoring test dataset |

### `src.models.markov.train`

用途：對 `front3`、`receive`、`late` 各訓練一個 interpolation n-gram Markov model。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--artifacts_dir` | 必填 | 例如 `artifacts/global` |
| `--experiment` | 必填 | `global`, `self_player`, `opponent` |
| `--topk` | `3` | 保留參數，目前主流程未輸出測試 metrics |

讀取：

```text
{artifacts_dir}/prepared/markov_{phase}_train.pkl
```

輸出：

```text
{artifacts_dir}/models/markov/{phase}/model.pkl
{artifacts_dir}/models/markov/{phase}/metadata.json
```

其中 `{phase}` 為 `front3`, `receive`, `late`。

### `src.models.xgb.train`

用途：訓練 unified XGBoost 二元勝率模型。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--artifacts_dir` | 必填 | 例如 `artifacts/global` |
| `--experiment` | 必填 | 決定 XGB 是否使用 playerId |
| `--seed` | `42` | XGB random seed |

讀取：

```text
{artifacts_dir}/prepared/scoring_train.pkl
{artifacts_dir}/prepared/scoring_test.pkl
```

輸出：

```text
{artifacts_dir}/models/xgb/unified/model.pkl
{artifacts_dir}/models/xgb/unified/feature_cols.json
{artifacts_dir}/models/xgb/unified/metadata.json
{artifacts_dir}/models/xgb/unified/metrics.json
```

`metrics.json` 會包含 overall、front3、receive、late 的 `auc`, `acc`, `logloss`, `brier`。

### `src/ev/compute_ev.py`

用途：計算策略 EV、聚合版 `P(B|A)`、以及 conditional response table。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--artifacts_dir` | 必填 | 例如 `artifacts/global` |
| `--experiment` | 必填 | `global`, `self_player`, `opponent` |
| `--phase` | 必填 | `front3`, `receive`, `late` |
| `--feature_type` | `action_spin` | `action` 或 `action_spin` |
| `--candidate_mode` | `observed` | `observed` 或 `full_c` |

`candidate_mode`：

| 值 | 說明 |
|---|---|
| `observed` | 只計算 train 中實際出現過的 entity + A + C |
| `full_c` | 對每個 observed entity + A，搭配該 phase 內所有 observed C 候選 |

讀取：

```text
{artifacts_dir}/models/markov/{phase}/model.pkl
{artifacts_dir}/prepared/markov_{phase}_train.pkl
{artifacts_dir}/prepared/scoring_train.pkl
{artifacts_dir}/models/xgb/unified/model.pkl
{artifacts_dir}/models/xgb/unified/metadata.json
```

輸出到 `{artifacts_dir}/ev/{phase}`：

| 命名 | 說明 |
|---|---|
| `ev_table_{feature_type}_{candidate_mode}.csv` | 主 EV 表 |
| `p_b_given_a_{feature_type}.csv` | 聚合後的 `P(B|A)` |
| `conditional_response_table_{feature_type}_{candidate_mode}.csv` | `P(win|A,B,C)` 條件反應表，並附同次計算的正式 `EV` |
| `metadata_{feature_type}.json` | 本次 EV 計算 metadata |

EV 表常見欄位：

| 欄位 | 說明 |
|---|---|
| `A1_playerId` | `self_player` 時出現，策略使用者 |
| `B1_playerId` | `opponent` 時出現，對手 |
| `A1_actionId`, `A1_spinId` | A 策略 |
| `C_actionId`, `C_spinId` | C 候選策略 |
| `n_context` | 用來平均 EV 的 A context 筆數 |
| `EV` | 策略期望勝率 |
| `count` | train 中該策略出現次數 |
| `train_winrate` | train empirical baseline |
| `usage_rate` | 同一 A 底下該 C 的使用率 |

Conditional response table 常見欄位：

| 欄位 | 說明 |
|---|---|
| strategy key columns | entity + A + C |
| `B1_actionId` | 假設對手下一拍 |
| `phase` | phase |
| `n_context` | 聚合的 context 數 |
| `p_b_given_a_context_mean/std` | Markov 機率平均與標準差 |
| `p_win_given_abc_mean/std/min/max` | XGB 預測勝率統計 |
| `EV` | 同一 entity + A + C 的正式策略期望勝率；各 B row 會帶相同值 |
| `count` | train 中實際觀察到的 entity + A + C 次數，供 Wilson CI 與信心度配色使用；full_c 未觀察策略為空值 |

### `src/ev/evaluate_ev.py`

用途：把 EV 表和 test set 策略勝率合併，計算 correlation、MSE、R2、top-k overlap、分箱 calibration，並畫 scatter plot。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--artifacts_dir` | 必填 | 例如 `artifacts/global` |
| `--experiment` | 必填 | `global`, `self_player`, `opponent` |
| `--phase` | 必填 | `front3`, `receive`, `late` |
| `--feature_type` | 必填 | `action`, `action_spin` |
| `--candidate_mode` | `observed` | EV 表候選模式 |
| `--ev_path` | `None` | 自訂 EV CSV；未給時讀預設路徑 |
| `--min_n_test` | `10` | 評估納入的最小 test 策略筆數 |
| `--n_bins` | `10` | EV 分箱數 |

預設讀取：

```text
{artifacts_dir}/ev/{phase}/ev_table_{feature_type}_{candidate_mode}.csv
{artifacts_dir}/prepared/scoring_test.pkl
```

輸出到 `{artifacts_dir}/ev/{phase}`：

| 命名 | 說明 |
|---|---|
| `ev_eval_{feature_type}_{candidate_mode}.csv` | EV 與 test stats 合併後完整表 |
| `ev_eval_filtered_{feature_type}_{candidate_mode}.csv` | 套用 `min_n_test` 後的評估表 |
| `ev_metrics_{feature_type}_{candidate_mode}.json` | MSE、R2、Pearson、Spearman、top-k overlap 等 |
| `ev_bin_summary_{feature_type}_{candidate_mode}.csv` | EV 分箱 calibration summary |
| `ev_scatter_{feature_type}_{candidate_mode}.pdf` | EV vs test winrate scatter plot |

### `src/ev/evaluate_empirical_baseline.py`

用途：用 train empirical strategy winrate 當 baseline，和 test strategy winrate 比較。

參數：

| 參數 | 預設 |
|---|---:|
| `--artifacts_dir` | 必填 |
| `--experiment` | 必填 |
| `--phase` | 必填 |
| `--feature_type` | 必填 |
| `--min_n_train` | `10` |
| `--min_n_test` | `10` |

輸出到 `{artifacts_dir}/ev/{phase}`：

| 命名 | 說明 |
|---|---|
| `baseline_train_winrate_{feature_type}_empirical_baseline.csv` | train empirical baseline |
| `baseline_eval_{feature_type}_empirical_baseline.csv` | baseline 與 test stats 合併表 |
| `baseline_eval_filtered_{feature_type}_empirical_baseline.csv` | 篩選後評估表 |
| `baseline_metrics_{feature_type}_empirical_baseline.json` | baseline metrics |

### `src/ev/evaluate_seen_lowshot.py`

用途：比較 EV 與 empirical baseline 在不同 train shot count 桶中的表現。

參數：

| 參數 | 預設 |
|---|---:|
| `--artifacts_dir` | 必填 |
| `--experiment` | 必填 |
| `--phase` | 必填 |
| `--feature_type` | 必填 |
| `--candidate_mode` | `observed` |
| `--ev_path` | `None` |
| `--min_n_test` | `3` |

shot bins：

| shot_bin | 定義 |
|---|---|
| `low_1_4` | `1 <= n_train <= 4` |
| `mid_5_19` | `5 <= n_train <= 19` |
| `high_20_plus` | `n_train >= 20` |

輸出到：

```text
{artifacts_dir}/ev/{phase}/seen_lowshot_{feature_type}_{candidate_mode}/
```

| 檔名 | 說明 |
|---|---|
| `{experiment}_{phase}_{feature_type}_seen_lowshot_merged.csv` | EV、baseline、test stats 合併表 |
| `{experiment}_{phase}_{feature_type}_seen_lowshot_summary.csv` | 依 shot bin 彙總的比較 metrics |
| `{experiment}_{phase}_{feature_type}_seen_lowshot_metadata.json` | metadata |

### `src/ev/evaluate_player_seen_lowshot.py`

用途：針對單一選手做 seen strategy + low-shot 分析。只適用 `self_player` 或 `opponent`。

參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `--artifacts_dir` | 必填 | artifact root |
| `--experiment` | 必填 | `self_player` 或 `opponent` |
| `--phase` | 必填 | phase |
| `--feature_type` | 必填 | feature type |
| `--candidate_mode` | `observed` | candidate mode |
| `--player_id` | 必填 | 指定選手 ID |
| `--player_role` | `auto` | `auto`, `self`, `opponent` |
| `--ev_path` | `None` | 自訂 EV CSV |
| `--min_n_test` | `3` | 最小 test count |

輸出到：

```text
{artifacts_dir}/ev/{phase}/player_seen_lowshot/
```

| 檔名 | 說明 |
|---|---|
| `{player_id}_{phase}_{feature_type}_player_seen_lowshot_merged.csv` | 該選手的策略合併表 |
| `{player_id}_{phase}_{feature_type}_player_seen_lowshot_summary.csv` | 該選手分桶 summary |
| `{player_id}_{phase}_{feature_type}_player_coverage.csv` | 所有選手 train/test row coverage |
| `{player_id}_{phase}_{feature_type}_player_seen_lowshot_metadata.json` | metadata |

### `src/ev/evaluate_ev_vs_baseline_logloss.py`

用途：用 weighted log loss 比較 EV 和 train empirical A-C baseline，特別適合評估 `full_c` 對 train-unseen A-C 的 coverage 優勢。

參數：

| 參數 | 預設 |
|---|---:|
| `--artifacts_dir` | 必填 |
| `--experiment` | 必填 |
| `--phase` | 必填 |
| `--feature_type` | 必填 |
| `--candidate_mode` | `full_c` |
| `--ev_path` | `None` |
| `--min_n_test` | `1` |
| `--eps` | `1e-6` |

輸出到：

```text
{artifacts_dir}/ev/{phase}/logloss_comparison/
```

命名 stem：

```text
{feature_type}_{candidate_mode}_vs_empirical_logloss
```

| 檔名 | 說明 |
|---|---|
| `comparison_{stem}.csv` | 方法比較 summary |
| `comparison_{stem}.json` | metadata + summary |
| `comparison_ev_eval_{stem}.csv` | EV 可評估的 test strategy |
| `comparison_baseline_eval_{stem}.csv` | empirical baseline 可評估的 test strategy |
| `comparison_ev_common_{stem}.csv` | EV 在 common strategy set 上的資料 |
| `comparison_baseline_common_{stem}.csv` | baseline 在 common strategy set 上的資料 |
| `comparison_ev_only_not_baseline_{stem}.csv` | EV cover 但 baseline 沒 cover 的 strategy |

### `src/ev/evaluate_cold_ac_quick.py`

用途：快速針對 test 出現但 train 沒出現的 cold A-C 現場計算 EV。

注意：目前這支腳本 import `compute_ev_entity_observed`，但 repository 中沒有對應 `.py` 原始檔，直接執行可能失敗。若要使用，需先改成 import 現有 [src/ev/compute_ev.py](/home/ubu/EWR/src/ev/compute_ev.py) 中的同名函式，或補回缺少的 module。

參數：

| 參數 | 預設 |
|---|---:|
| `--artifacts_dir` | 必填 |
| `--experiment` | 必填 |
| `--phase` | 必填 |
| `--feature_type` | 必填 |
| `--min_n_test` | `1` |
| `--min_c_per_a` | `2` |
| `--max_targets` | `0` |
| `--progress_every` | `20` |

預期輸出到：

```text
{artifacts_dir}/ev/{phase}/cold_ac_quick_{feature_type}/
```

| 檔名 | 說明 |
|---|---|
| `cold_ac_targets.csv` | 可計算 EV 的 cold A-C |
| `cold_ac_no_train_a.csv` | A 在 train 完全不存在，無法計算 EV 的 cold A-C |
| `cold_ac_ev_eval.csv` | cold A-C EV 評估表 |
| `cold_ac_per_a_metrics.csv` | 依 A 分組的 metrics |
| `cold_ac_overall_metrics.json` | overall metrics |

## 專案檔案說明

### 根目錄

| 檔案/資料夾 | 說明 |
|---|---|
| [requirements.txt](/home/ubu/EWR/requirements.txt) | 主專案 Python 套件版本 |
| [prompt.txt](/home/ubu/EWR/prompt.txt) | 常用指令筆記 |
| [專案說明.txt](/home/ubu/EWR/專案說明.txt) | 專案概念草稿與數學定義 |
| [interp_ngram_markov.py](/home/ubu/EWR/interp_ngram_markov.py) | `InterpNGramConditional`，插值式 n-gram conditional Markov model |
| `data/` | 原始資料與 player mapping |
| `代號對應/` | action/spin/point/hand 等代碼對照表 |
| `artifacts/` | prepared data、model、EV、evaluation 輸出 |


### `data/`

| 檔案 | 說明 |
|---|---|
| [data/data_playerencorder.csv](/home/ubu/EWR/data/data_playerencorder.csv) | 原始逐拍資料 |
| [data/player_id_mapping.csv](/home/ubu/EWR/data/player_id_mapping.csv) | player id 與姓名/統計對照 |

### `代號對應/`

| 檔案 | 說明 |
|---|---|
| `action_type.csv` | 球種/action 代碼 |
| `spin_type.csv` | 旋轉代碼 |
| `point_type.csv` | 落點代碼 |
| `hand_type.csv` | 持拍手代碼 |
| `strength_type.csv` | 力道代碼 |
| `strick_type.csv` | 拍數/擊球類型代碼 |
| `position_type.csv` | 位置代碼 |
| `outcome_type.csv` | 結果代碼 |

### `src/core/`

| 檔案 | 說明 |
|---|---|
| [src/core/enums.py](/home/ubu/EWR/src/core/enums.py) | phase id mapping 與 experiment dataclass |

### `src/data/`

| 檔案 | 說明 |
|---|---|
| [src/data/preprocess.py](/home/ubu/EWR/src/data/preprocess.py) | rally 排序、group、safe type conversion、common context |
| [src/data/io.py](/home/ubu/EWR/src/data/io.py) | 讀取並驗證原始 rally CSV |
| [src/data/split.py](/home/ubu/EWR/src/data/split.py) | 依 rally key 做 train/test split |
| [src/data/builders_markov.py](/home/ubu/EWR/src/data/builders_markov.py) | 建立 Markov `(hist, next_type, context)` pairs |
| [src/data/builders_scoring.py](/home/ubu/EWR/src/data/builders_scoring.py) | 建立 XGB scoring rows：front3、receive、late |

### `src/features/`

| 檔案 | 說明 |
|---|---|
| [src/features/markov_features.py](/home/ubu/EWR/src/features/markov_features.py) | Markov 欄位整理與 backoff context 設定 |
| [src/features/xgb_features.py](/home/ubu/EWR/src/features/xgb_features.py) | XGB feature columns、label column、dataset finalization |

### `src/pipelines/`

| 檔案 | 說明 |
|---|---|
| [src/pipelines/prepare_data.py](/home/ubu/EWR/src/pipelines/prepare_data.py) | 主資料準備 pipeline |

### `src/models/`

| 檔案 | 說明 |
|---|---|
| [src/models/markov/train.py](/home/ubu/EWR/src/models/markov/train.py) | 訓練 phase-specific Markov model |
| [src/models/xgb/train.py](/home/ubu/EWR/src/models/xgb/train.py) | 訓練 unified XGB scoring model |

### `src/ev/`

| 檔案 | 說明 |
|---|---|
| [src/ev/pb_given_a.py](/home/ubu/EWR/src/ev/pb_given_a.py) | 估計與輸出 `P(B|A)`、`P(B|A,context)` 的工具函式 |
| [src/ev/compute_ev.py](/home/ubu/EWR/src/ev/compute_ev.py) | 主 EV 計算入口 |
| [src/ev/evaluate_ev.py](/home/ubu/EWR/src/ev/evaluate_ev.py) | EV 對 test winrate 的策略層級評估 |
| [src/ev/evaluate_empirical_baseline.py](/home/ubu/EWR/src/ev/evaluate_empirical_baseline.py) | empirical baseline 評估 |
| [src/ev/evaluate_seen_lowshot.py](/home/ubu/EWR/src/ev/evaluate_seen_lowshot.py) | seen strategy low-shot 分桶評估 |
| [src/ev/evaluate_player_seen_lowshot.py](/home/ubu/EWR/src/ev/evaluate_player_seen_lowshot.py) | 單一選手 low-shot 分桶評估 |
| [src/ev/evaluate_ev_vs_baseline_logloss.py](/home/ubu/EWR/src/ev/evaluate_ev_vs_baseline_logloss.py) | EV vs empirical baseline weighted logloss 比較 |
| [src/ev/evaluate_cold_ac_quick.py](/home/ubu/EWR/src/ev/evaluate_cold_ac_quick.py) | cold A-C 快速評估；目前需修 import 後使用 |



## Artifact 目錄結構

標準建議：

```text
artifacts/
  {experiment}/
    prepared/
      markov_{phase}_train.pkl
      markov_{phase}_test.pkl
      scoring_train.pkl
      scoring_test.pkl
    models/
      markov/
        {phase}/
          model.pkl
          metadata.json
      xgb/
        unified/
          model.pkl
          feature_cols.json
          metadata.json
          metrics.json
    ev/
      {phase}/
        ev_table_{feature_type}_{candidate_mode}.csv
        p_b_given_a_{feature_type}.csv
        conditional_response_table_{feature_type}_{candidate_mode}.csv
        metadata_{feature_type}.json
        ev_eval_{feature_type}_{candidate_mode}.csv
        ev_eval_filtered_{feature_type}_{candidate_mode}.csv
        ev_metrics_{feature_type}_{candidate_mode}.json
        ev_bin_summary_{feature_type}_{candidate_mode}.csv
        ev_scatter_{feature_type}_{candidate_mode}.pdf
```

其中：

- `{experiment}`：`global`, `self_player`, `opponent`
- `{phase}`：`front3`, `receive`, `late`
- `{feature_type}`：`action`, `action_spin`
- `{candidate_mode}`：`observed`, `full_c`

## Dashboard 資料命名補充

目前 dashboard 的資料檔命名和主 pipeline 的 artifact 命名不完全一致。常見 dashboard 檔名格式：

```text
{view}_{phase_alias}_conditional_response_table_{feature_type}.csv
```

例子：

```text
tb-ev-dashboard/data/global_late_conditional_response_table_action.csv
```

Dashboard 裡的 phase alias：

| dashboard | pipeline |
|---|---|
| `front` | `front3` |
| `last` / `late` | `late` |
| `receive` | `receive` |

## 常用組合

跑完整三個 experiment：

```bash
for exp in global self_player opponent; do
  python -m src.pipelines.prepare_data --out-dir artifacts/${exp}/prepared --experiment ${exp}
  python -m src.models.markov.train --artifacts_dir artifacts/${exp} --experiment ${exp}
  python -m src.models.xgb.train --artifacts_dir artifacts/${exp} --experiment ${exp}
done
```

對所有 phase 計算 `action` + `observed` EV：

```bash
for phase in front3 receive late; do
  python -u src/ev/compute_ev.py \
    --artifacts_dir artifacts/global \
    --experiment global \
    --phase ${phase} \
    --feature_type action \
    --candidate_mode observed
done
```

對 `full_c` 做 logloss 比較：

```bash
python -u src/ev/compute_ev.py \
  --artifacts_dir artifacts/global \
  --experiment global \
  --phase front3 \
  --feature_type action \
  --candidate_mode full_c

python -u src/ev/evaluate_ev_vs_baseline_logloss.py \
  --artifacts_dir artifacts/global \
  --experiment global \
  --phase front3 \
  --feature_type action \
  --candidate_mode full_c \
  --min_n_test 1
```

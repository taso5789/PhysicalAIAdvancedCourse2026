# 日本語の指示で動くロボット（Physical AI 応用1・応用2 最終課題）

このリポジトリには2つの作品があります。どちらも MuJoCo と Python だけで、Windows 上で動きます。

| 作品 | 内容 |
|---|---|
| **応用2：ホワイトボードを拭き取る移動マニピュレータ** | 台車＋6軸アームが、日本語の指示でホワイトボードの落書きを拭き取る。学習した分類器で指示を読み取り、自作の運動学・動力学モデルでパッドを押す力を制御する。この README の前半 |
| 応用1：日本語の指示で動く移動ロボット | 二輪ロボットが、Claude の立てた計画に従って目標を探し、近づき、止まる。応用2 の出発点。この README の[後半](#応用1日本語の指示で動く移動ロボット) |

---

# 応用2：日本語の指示でホワイトボードを拭き取る移動マニピュレータ

![デモ動画の1コマ](docs/images/wipe_demo.png)

「ホワイトボードを全部きれいにして」と頼むと、ロボットは次のように動きます。

1. 枠の色（赤・緑・青）を手がかりにボードを探し、正面 0.58 m まで移動する
2. 頭部カメラ（色画像＋距離画像）で板面の位置と向き、落書きの範囲と量を測る
3. イレーザーパッドを板面に押し付け、決めた力（4 / 8 / 14 N）を保ったまま往復して拭く
4. もう一度カメラで見て、残っていれば拭き直す。同じ強さで落ちないインク（油性）は、強さを上げる

提出デモでは、ラベル付きの日本語例文から学習した分類器が、文字 n-gram の類似度で「拭く」「見るだけ」「対象外」と力の指定を読み取ります。対象色は指示から抽出し、再確認や拭き直しにはカメラで測った残量を使います。
Claude 連携モードでは、Claude にカメラ画像と測定値を返し、道具を1つずつ選ばせる構成です。

レポート：[docs/report2.html](docs/report2.html)　動画：https://www.youtube.com/watch?v=5nYWLAxOCPc

## しくみ

```
日本語の指示
   │
   ▼
判断役 ………………… 日本語の指示分類と、測定結果に応じた作業の進行               src/local_intent.py, src/agent.py
   │  approach_board(色) / inspect_board(色) / wipe_board(色, 強さ)
   ▼
スキル …………………… 移動・確認・拭き取りの3つの動作                              src/skills.py
   ├─ 移動 ……… 車輪オドメトリで自己位置を追い、カメラで見つけたボードの正面へ      src/navigation.py
   ├─ 認識 ……… 距離画像を3次元点にして平面を当てはめ、落書きを 1 cm 格子に集計    src/board_perception.py
   └─ 拭き取り … 板に沿う方向はインピーダンス制御、押す方向は力制御                src/arm_control.py
                 運動学（指数積・ヤコビアン・逆運動学）                           src/kinematics.py
                 動力学（再帰ニュートン・オイラー法・慣性行列）                    src/dynamics.py
   ▼
MuJoCo …………………… 台車、6軸アーム（トルク指令）、手首の力覚センサ、頭部カメラ、    src/wipe_sim.py
                    こすると薄くなるインク                                      assets/wipe_room.xml
```

ロボットが使ってよい情報（関節角、車輪の回転角、力覚センサ、カメラ画像）と、評価のためだけの真値（ボードの位置、インクの残量、接触力）は、
シミュレータのクラスの中で分けてあります。制御・認識・判断は前者だけで動きます。

### 講義で学んだ理論を、ライブラリに頼らず実装した部分

| 講義（応用2） | 実装したもの | 確かめ方 |
|---|---|---|
| 空間の記述、運動学 | 指数積による順運動学、空間・物体ヤコビアン、ニュートン法の逆運動学 | MuJoCo のモデルと照合（手先の位置・姿勢、ヤコビアンとも誤差 1e-9 未満） |
| 動力学 | 再帰ニュートン・オイラー法、慣性行列、重力・コリオリ項 | MuJoCo の計算と照合（慣性行列・重力項 1e-9 未満、逆動力学 1e-8 未満） |
| 制御 | 計算トルク法、インピーダンス制御、法線方向の力制御（PI）、触れるまで近づく動作、台形速度・5次多項式の軌道 | 物理シミュレーションで、追従誤差・押す力・消え方を測定 |

### インクが消える仕組み（シミュレータ側）

落書きは 1 cm 角のセルの集まりで、パッドの下にあるセルは「押す圧力 × こすった距離」に比例して薄くなります。

```
1回こすって減る量 = k × max(圧力 − p0, 0) × こすった距離      水性：k=0.020, p0=100 Pa ／ 油性：k=0.016, p0=480 Pa
```

水性は普通の強さ（8 N）1回で消え、油性は 8 N では1回に約 26% しか落ちず、14 N なら1回で消えます。
ロボットはインクの種類を知らされないので、拭いた結果を見て強さを決めます。

## 結果

| 評価 | 結果 |
|---|---|
| 通し試験（落書きの種類・形・位置、出発位置、カメラの距離誤差 ±1.5% を乱数で変えて 20 回。判断は決まった手順の代役） | 20 回すべて成功（3枚とも落書きの残り 2% 未満） |
| 日本語指示のシナリオ試験（対象・順序・力の指定、確認だけの指示など） | ローカル分類器は 10 件中 10 件、定型手順は 10 件中 4 件で判定条件を満たした。[分類器の評価記録](docs/results/agent_local.json) |
| 押す力の精度（カメラの距離誤差 ±2%、板面の位置の推定誤差 −14〜+14 mm） | 力制御：どの条件でも 8.0 N（標準偏差 0.5 N）。位置の目標だけ：0〜39 N |
| 板面の位置を、触れて測る | カメラの推定誤差（最大 10 mm）を、触れた位置から平均 0.23 mm の差で求められた |
| 押せる力の上限 | 20 N までは台車が 2 mm も動かない。26 N で滑り始め、32 N で台車が押し負ける |
| ボード正面への位置決め（60 回） | 横ずれ最大 1.4 mm、向きのずれ最大 0.26 度 |

![力制御の有無の比較](docs/images/fig_control.png)

![強さとインクの種類](docs/images/fig_strength.png)

数値は [docs/results/](docs/results/) にあり、下の「評価実験」のコマンドで作り直せます。

## セットアップ

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

提出デモの `--agent local` はオフラインで動きます。`--agent llm` で Claude を使う場合は `.env.example` を `.env` にコピーし、`ANTHROPIC_API_KEY` を設定します（`.env` は Git の管理対象外）。`ANTHROPIC_MODEL` が空欄なら `claude-opus-5-5` を使います。
描画には OpenGL に対応したグラフィックス環境が、動画の文字には Windows の日本語フォント（メイリオなど）が必要です。

## 使い方

```powershell
# ローカル分類器で指示を読み取り、作業する
.\.venv\Scripts\python.exe src\wipe_main.py "ホワイトボードを全部きれいにして" --agent local

# 落書きの配置を変える、録画する、記録を残す
.\.venv\Scripts\python.exe src\wipe_main.py "青いボードだけ消して" --agent local --boards "red=water,green=water/zigzag,blue=oil" --record outputs\blue.mp4 --log outputs\blue.json

# API を使わない動作確認（決まった手順の代役。AI ではない）
.\.venv\Scripts\python.exe src\wipe_main.py "ホワイトボードを全部きれいにして" --agent mock
```

| オプション | 内容 |
|---|---|
| `--agent local / llm / mock` | `local` は学習した分類器、`llm` は Claude（オプション省略時）、`mock` は比較用の定型手順 |
| `--boards` | 落書きの配置。`色=インク/形`。インクは `water`（水性）・`oil`（油性）・`none`、形は `scribble`・`cross`・`circle`・`zigzag` |
| `--depth-scale` | カメラの距離の倍率誤差（既定 1.01 ＝ 1% 遠く見える） |
| `--start` | ロボットの初期位置と向き `x,y,角度[deg]` |
| `--record` / `--log` | 録画（mp4）と記録（json）の保存先 |

## テスト

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

API を呼ばずにテストできます。RGB-D カメラを使う結合テストには OpenGL が必要です。

| ファイル | 確かめていること |
|---|---|
| `tests/test_kinematics.py` | 自作の運動学が MuJoCo のモデルと一致する。逆運動学が解ける |
| `tests/test_dynamics.py` | 自作の動力学（慣性行列・重力・コリオリ・逆動力学）が MuJoCo と一致する |
| `tests/test_arm_control.py` | 軌道（5次多項式・台形速度）、拭き取り経路が落書きを覆うこと、制御器の段階の切り替え |
| `tests/test_board_perception.py` | 合成した画像から、板面の位置・向きと落書きの範囲・量を正しく求められる |
| `tests/test_wipe_sim.py` | 物理シミュレーションで、関節の軌道追従、オドメトリ、力制御での拭き取り、インクの減り方が式どおりであること、通しの作業 |
| `tests/test_agent.py` | 判断役のループ（API は模擬）：結果を見て拭き直す、上限を守る、エラーを LLM に返す、応答の異常を止める |
| `tests/test_planner_executor.py` | 応用1：計画の検証と実行の中止 |

## 評価実験

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_wipe.py control strength push   # 力制御の有無、強さ×インク、押せる力の上限（約6分）
.\.venv\Scripts\python.exe scripts\evaluate_wipe.py random --trials 20      # 乱数配置での通し試験（約10分）
.\.venv\Scripts\python.exe scripts\evaluate_agent.py --agent local          # 学習例に含まれない指示で評価
.\.venv\Scripts\python.exe scripts\evaluate_agent.py --agent mock           # 言い方を変えた指示 10 種類（代役）
.\.venv\Scripts\python.exe scripts\evaluate_agent.py --agent llm            # 同じ 10 種類を Claude で（API を使う）
.\.venv\Scripts\python.exe scripts\plot_wipe.py                             # docs/results/*.json から図を描く
```

## 提出用の動画

```powershell
.\.venv\Scripts\python.exe scripts\build_video2.py --agent local --output "outputs\PAI最終課題_taso5789.mp4"
.\.venv\Scripts\python.exe scripts\build_video2.py                # Claude で録画（API を使う）→ outputs\wipe_demo.mp4
.\.venv\Scripts\python.exe scripts\build_video2.py --agent mock   # API を使わない下見 → outputs\wipe_preview.mp4
```

場面ごとに録画して1本につなぎます。画面収録はせず、シミュレータの描画から直接 mp4 を作ります。早送りは最大2倍で、倍率を画面の右下に表示します。

## 構成（応用2）

| パス | 内容 |
|---|---|
| `assets/wipe_room.xml` | 部屋、3枚のホワイトボード、台車＋6軸アーム＋パッド、力覚センサ、頭部カメラ（MJCF） |
| `src/kinematics.py` | 運動学（指数積、ヤコビアン、逆運動学） |
| `src/dynamics.py` | 動力学（再帰ニュートン・オイラー法、慣性行列） |
| `src/arm_control.py` | 関節の軌道追従（計算トルク法）、拭き取りの制御（インピーダンス＋力制御） |
| `src/board_perception.py` | 板面の位置・向きの推定と、落書きの地図 |
| `src/navigation.py` | オドメトリと、ボード正面への移動 |
| `src/skills.py` | 判断役が使う3つの動作（移動・確認・拭き取り） |
| `src/agent.py` | 分類器を使った作業ループ、Claude の道具呼び出し、比較用の定型手順 |
| `src/local_intent.py` | ラベル付き例文と文字 n-gram 分類器 |
| `src/wipe_sim.py` | シミュレーション環境（センサ、台車の駆動、インクが消える仕組み） |
| `src/wipe_recording.py` | 録画（映像に、指示・判断・押す力などを重ねる） |
| `src/wipe_main.py` | 実行入口 |
| `scripts/evaluate_wipe.py`, `scripts/evaluate_agent.py`, `scripts/plot_wipe.py` | 評価実験と図 |
| `scripts/build_video2.py` | 提出用動画の作成 |
| `docs/report2.html` | レポート |

## 制限（応用2）

- シミュレーションだけで、実機では試していません。インクの消え方は、圧力と距離に比例する単純な式です。
- ボードは枠の色で見分けます。同じ色のボードが2枚ある場合や、枠のないボードには対応していません。
- ローカル分類器は1回の指示で拭き取りと状態確認のいずれかを選びます。ボードごとに作業や力の指定が異なる場合は、指示を分けてください。対象を特定できない除外指定では、動かずに再入力を促します。
- 障害物のない部屋を前提にしています。経路上に物があると避けられません。
- 拭けるのは、アームが届く範囲（ボード中心から左右 ±0.37 m、上下 ±0.20 m にパッドの中心）です。
- 落書きの面積は、格子のずれのぶん1〜2割大きめに出ます（残りの割合は、濃さの合計で測るので影響を受けにくい）。

---

# 応用1：日本語の指示で動く移動ロボット

Physical AI 応用1講座 最終課題。

日本語で「青いボールを確認してから、緑の箱の前で止まって」のように指示すると、LLM（Claude API）が行動計画を立て、MuJoCo 上の二輪ロボットが前方カメラの画像を頼りに目標を探し、近づき、止まります。

```
日本語の指示 → LLM（行動計画）→ 計画の検証 → 実行器
前方カメラ（色画像＋距離画像）→ 色と距離の認識 → 移動制御 → 二輪ロボット
```

- **計画**：LLM はツール呼び出し `submit_plan` で `search`（探索）・`approach`（接近）・`stop`（停止）の計画だけを返します。モーター値やコードは生成させません。
- **検証**：受け取った計画はプログラム側でも検査します（1〜8動作、対象は red / green / blue のみ、最後は stop）。不正な計画や失敗した動作があれば、残りの実行を中止します。
- **認識と制御**：カメラの色画像と距離画像だけで目標の方向と距離を求めます。物体の座標は制御に使いません。

セットアップは応用2と同じです。レポート：[docs/report.html](docs/report.html)

## 使い方（応用1）

### 日本語の指示で動かす

```powershell
.\.venv\Scripts\python.exe src\main.py --instruction "青いボールを確認してから、緑の箱の前で止まって"
.\.venv\Scripts\python.exe src\main.py --instruction "赤い箱へ行って" --plan-only
```

`--plan-only` は計画を表示するだけでロボットを動かしません（API は呼び出します）。`--headless` で画面なしで実行できます。実行ログと画像は `outputs/instruction/` に保存されます。

API を使わない確認用に `--planner mock` があります。文中の「赤・緑・青」を順に拾うだけの単純な規則で、AI は使いません。

### 手動操作

```powershell
.\.venv\Scripts\python.exe src\main.py
```

↑/↓ で前進・後退、←/→ で旋回、Space で停止、Backspace で初期位置に戻ります（英字キーは MuJoCo ビューアの表示切替に割り当てられているため使いません）。

### 色を指定して自動接近

```powershell
.\.venv\Scripts\python.exe src\main.py --target green
```

見えなければその場で回転して探し、見えたら画像の中央に合わせて近づき、目標面まで約 0.65 m で止まります。

### 録画と提出用動画

```powershell
.\.venv\Scripts\python.exe src\main.py --instruction "青いボールを確認してから、緑の箱の前で止まって" --headless --record outputs/demo.mp4
.\.venv\Scripts\python.exe scripts\build_video.py --demo outputs/demo.mp4 --output outputs/submission.mp4
```

1つ目は実行の様子を MP4（1280×720、10fps、通常速度）に保存し、指示・計画・実行中の手順・前方カメラ映像を重ねて表示します。2つ目は説明スライドを加えて1〜3分の動画にまとめます。既存のファイルは上書きしません。

### 動作確認

```powershell
.\.venv\Scripts\python.exe src\main.py --check
.\.venv\Scripts\python.exe src\main.py --check-autonomy
```

順に、移動とカメラ描画の確認、3色それぞれへの探索・接近の確認（目標座標は合否判定にだけ使用）です。いずれも API は呼び出しません。

## 構成（応用1）

| パス | 内容 |
|---|---|
| `assets/room.xml` | 部屋・目標・二輪ロボット・前方カメラ（MJCF） |
| `src/sim.py` | シミュレーションと二輪の速度制御 |
| `src/perception.py` | 色画像と距離画像からの目標認識 |
| `src/autonomy.py` | 探索・接近の制御 |
| `src/planner.py` | LLM による行動計画と計画の検証 |
| `src/executor.py` | 計画の順次実行 |
| `src/recording.py` | MP4 録画 |
| `scripts/build_video.py` | 説明スライドを加えた提出用動画の作成 |
| `docs/report.html` | レポート |

## 制限（応用1）

各色1個の目標と、障害物のない部屋を前提にしています。同じ色の物体の区別、形の認識、障害物回避、実行結果に基づく再計画には対応していません（再計画は応用2で実装しました）。

# mmd-mcp-server

**MikuMikuDance を、自然言語で動かす MCP サーバー。**

LLM（Claude Desktop / Cursor / ChatGPT など）から MikuMikuDance を端から端まで操作します。
モーション（.vmd）、モデル参照（.pmx）、プロジェクト（.pmm）、カメラワーク、照明、MMEエフェクト、
動画レンダリングまで、すべて対話で完結します。

> 「ミクに10秒お辞儀させて、カメラはPV風、照明は夕焼けで」→ 読み込めば動く .vmd が3つ出てきます。

このREADME 1枚で導入から実運用まで完結します。

---

## 目次

- [30秒で始める](#30秒で始める)
- [動作環境](#動作環境)
- [インストール](#インストール)
- [MCPクライアントへの登録](#mcpクライアントへの登録)
- [最初のワークフロー](#最初のワークフロー)
- [設計思想（3本柱）](#設計思想3本柱)
- [安全設計：二重の防御](#安全設計二重の防御)
- [機能一覧](#機能一覧)
- [ツールリファレンス（全64個）](#ツールリファレンス全64個)
- [CLIリファレンス](#cliリファレンス)
- [設定ファイル](#設定ファイル)
- [MMDの落とし穴](#mmdの落とし穴)
- [トラブルシューティング](#トラブルシューティング)
- [開発とテスト](#開発とテスト)
- [ライセンス](#ライセンス)

---

## 30秒で始める

```bash
pip install -e ".[all]"     # または pip install mmd-mcp-server[all]
mmd-mcp setup               # 設定ファイルを作り、MMDとFFmpegを自動検出
mmd-mcp doctor              # 何が使えて何が足りないかを診断
```

`setup` の最後に、MCPクライアントへ貼り付けるJSONがそのまま表示されます。

---

## 動作環境

| 項目 | 要件 |
|------|------|
| Python | 3.10 以上 |
| OS（生成のみ） | Windows / macOS / Linux |
| OS（MMD実機操作） | **Windows のみ** |
| MikuMikuDance | 実機操作・レンダリング時のみ必要 |
| FFmpeg | MP4/HEVC書き出し時のみ必要 |

**重要：** モーション・カメラ・照明・リップシンクの**生成は全OSで動きます**。
Windowsが必要なのは、MMDのウィンドウを実際に操作する部分だけです。
Mac/Linuxで .vmd を作り、Windowsに持っていって読み込む、という使い方ができます。

---

## インストール

```bash
git clone https://github.com/ailingmeng585-ship-it/MikuMikuDanceMCP.git
cd MikuMikuDanceMCP
pip install -e ".[all]"
```

### 用途別インストール

依存は**すべて任意**です。必要なものだけ入れてください。

```bash
pip install -e .                # コア（パーサー・モーション生成・カメラ・照明）
pip install -e ".[mcp]"         # + MCPサーバー通信（stdio/SSE）
pip install -e ".[audio]"       # + BPM解析・音声リップシンク（librosa）
pip install -e ".[vision]"      # + 画面評価・骨格検出（OpenCV / MediaPipe）
pip install -e ".[win32]"       # + MMD実機操作（Windows専用）
pip install -e ".[dev]"         # + pytest / ruff
```

`mcp` すら任意なのは意図的です。パーサーとモーション生成は**普通のPythonライブラリ**として
単体で使えますし、テストスイート全体がSDKなしで通ります。

---

## MCPクライアントへの登録

`mmd-mcp setup` が出力したJSONを、クライアントの設定ファイルに貼り付けます。
`mmd-mcp client-config` でいつでも再表示できます。

```json
{
  "mcpServers": {
    "mmd": {
      "command": "mmd-mcp",
      "args": ["serve", "--config", "C:/Users/you/config.yaml"]
    }
  }
}
```

| クライアント | 設定ファイルの場所 |
|-------------|-------------------|
| Claude Desktop (Windows) | `%APPDATA%\Claude\claude_desktop_config.json` |
| Claude Desktop (macOS) | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Cursor | プロジェクト内の `.cursor/mcp.json` |

登録後、クライアントを再起動してください。

---

## 最初のワークフロー

LLMに話しかけるだけです。内部ではこう動きます。

```
1. get_mmd_guidelines()      MMDの流儀を読み込む（LLMが最初に呼ぶ）
2. build_asset_index()       モデル・モーションのライブラリを索引化
3. search_assets("ミク")      使うモデルを探す
4. generate_motion("bow")    モーションを生成 → ハンドルが返る（まだディスクに書かない）
5. check_motion_quality()    破綻・ジッター・キー過多を検査
6. cleanup_motion()          スムージング＋ジンバルロック補正＋キー間引き
7. save_motion()             ★ここで初めてユーザー承認を求める★
8. → MMDで読み込み、AVI出力
9. render_video()            ★承認★ FFmpegでMP4へ
```

**生成は無料、保存は有料**という設計です。
`generate_*` はメモリ上のハンドルを返すだけで、ディスクには一切触れません。
`save_motion()` を呼んだ瞬間に承認ゲートが立ちます。

### 出力された .vmd をMMDで読む

| ファイル | 読み込み先 |
|---------|-----------|
| モーション | モデルを選択して「モーションデータ読込」 |
| リップシンク | 同上（モデルに読む） |
| カメラ | **カメラ・照明** トラックを選択してから読込 |
| 照明 | **カメラ・照明** トラックを選択してから読込 |

カメラ用 .vmd をモデルに読み込むと**何も起きません**（エラーも出ません）。
MMDで最も多い事故なので、`get_mmd_guidelines("camera")` にも明記してあります。

---

## 設計思想（3本柱）

### 1. ハイブリッド統合

バイナリ直接操作と実機GUI操作の**両方**を持ちます。

- **直接I/O** — .vmd / .pmx / .pmm を自前パーサーで高速に読み書き・解析。MMDの起動すら不要。
- **実機制御** — Win32 API / GUI自動化 / 画像認識でMMDをリアルタイムに操作。

生成だけならMMDは要りません。実機操作が必要な場面（レンダリング、目視確認）でだけWindowsを使います。

### 2. ユーザーファーストの安全設計

後述の[二重の防御](#安全設計二重の防御)を参照。**推測せず、必ず訊く**が原則です。

### 3. マルチAI協調開発

ドメインごとに低結合なクリーンアーキテクチャ。各モジュールを別々のAIエージェント
（Antigravity / Claude / Cursor / ChatGPT / GitHub Copilot）や人間が独立して実装・拡張できます。

```
parsers/  →  core/  →  mcp_tools/  →  main.py
              ↑
        win32_gui/, audio_sync/, asset_manager/
```

依存は**必ず左から右へ**。`parsers/` は `core/` を知らず、`core/` は `mcp_tools/` を知りません。
この一方向性が、あるAIが `core/ik_solver.py` を書き換えても他のモジュールが壊れないことを保証します。
詳細は [CONTRIBUTING.md](CONTRIBUTING.md) を参照。

---

## 安全設計：二重の防御

### 防御1：ワークスペース・サンドボックス

書き込みは `config.yaml` に列挙されたフォルダの**内側だけ**に制限されます。
外へのパスは拒否されます。これは回避すべきバグではなく仕様です。

- アセットライブラリは **読み取り専用** として登録されます（他人のモデルコレクションを壊さないため）
- 拡張子ホワイトリストとファイルサイズ上限（既定 2048MB）も効きます

### 防御2：実行前のユーザー承認

以下の5操作は、実行前に必ず人間の同意を求めます。

| アクション | 対象 |
|-----------|------|
| `file_write` | .vmd / .pmx の保存 |
| `project_update` | .pmm の書き換え |
| `render` | 動画レンダリング（長時間） |
| `process_launch` | MMDプロセスの起動 |
| `pose_fix` | 物理演算破綻の自動補正 |

#### 承認プロトコル

```
1. ツールを普通に呼ぶ
   → {"status": "approval_required", "approval_token": "...", "summary": "...", "details": {...}}

2. summary と details を人間に見せる
   → 「motion.vmd に 1,240 キーを保存します（既存ファイルを上書き）。よろしいですか？」

3. 人間が「はい」と言ったときだけ approve_action(token)
   人間が「いいえ」なら reject_action(token)

4. 同じツールを approval_token= 付きで再度呼ぶ
```

トークンは **単回限り・アクション限定・時限式（既定900秒）・再起動で失効** です。
`details` には「何を・どこに・どれだけ・上書きするか」が必ず入ります。
「書き込みますか？」だけでは同意になりません。

---

## 機能一覧

### モーション（.vmd）

- **完全なベジェ補間** — 制御点4つ（0〜127整数域）を直接編集。MMDの補間グラフと同じ数値
- **イージングプリセット12種** — `linear` / `ease_in_out` / `snap` など
- 手足の**IK**（CCD法・2ボーン解析解）
- **自動スケールリターゲット** — 身長差を吸収してモデル間でモーションを流用
- **非標準ボーン対応** — VRoid / Biped / 英語名を別名辞書＋骨格の幾何解析でマッピング、PMXボーン名の自動リネーム
- **ハイブリッド合成** — ライブラリ検索＋ブレンド と 完全プロシージャル生成（ゼロから構築）
- **スマート補間** — 回転はSlerp、モーフはLerp。切り替え可能
- **クリーンアップ** — ジッター除去／ジンバルロック起因の回転飛び補正／キー間引き
- ボーンフィルタ・左右ミラー・加算レイヤー
- ジェスチャー6種 / ポーズ22種を内蔵

### 表情・リップシンク・台本（.vmd モーフ）

- **WAV音素解析** → あいうえお口形モーフ
- **感情解析** → 目・眉モーフ ＋ ランダムまばたき（入れないと死んで見えます）
- **台本一括生成** — セリフ全体を1コールでモーション化
- **モーフ排他制御** — 口モーフ合計を1.0にクランプ。**顔メッシュの破綻を物理的に防ぎます**
- **比率変換** — 「喜び80% + 驚き20%」をそのままモーフ重みへ
- 感情11種 / 排他グループ4種

### カメラ・視線・複数キャラ

- 被写体ボーンの**自動追尾**
- **シネマティックプリセット** — PV / ライブ / 対話 など6スタイル、ショット15種
- 音楽のダウンビートに**カット点を同期**（`analyze_music` 連携）
- **3D IK視線** — 黄金比 **目70% / 頭20% / 首10%** で自然な注視
- 視線シナリオ — 「チラ見」「目を逸らす」「見つめ合う」
- 複数キャラのタイムライン・フォーメーション11種・受け渡し同期

### 物理・環境・MME・レンダリング

- MMD標準のBullet物理が**常に正**。勝手に上書きしません
- 破綻検出時は**修正提案**を返すだけ。適用には必ず承認が必要
- **外部親（OP）** の自動登録とタイムライン切り替え
- **照明** — 動的グラデーション（夕焼け／ライブ）、RGB・方向、セルフシャドウ
- **MME** — AutoLuminous / RayMMD など7プリセット、競合警告つき
- 風・重力のキーフレーム制御（重力7プリセット）
- **レンダリング** — MMDのAVI出力 → FFmpegで高品質MP4（H.264/HEVC）＋音声結合
- **.pmm 直接読み書き** — 長さを保つパッチのみ、自動バックアップつき

### ビジョン・フィードバック

- **二重検証** — Vision-LLM（構図・表情・光）＋ MediaPipe/OpenPose（骨格の見切れ・破綻を数値評価）
- 評価結果から具体的なカメラ修正案（パン・ズーム・照明）を生成

---

## ツールリファレンス（全64個）

### メタツール（7）— まずここから

| ツール | 用途 |
|--------|------|
| `get_mmd_guidelines` | **最初に呼ぶ。** MMDの流儀11トピック |
| `list_capabilities` | 使える語彙18カテゴリ（プリセット名を推測しないこと） |
| `request_approval` | 事前に承認を取る（通常は不要） |
| `approve_action` | 人間が「はい」と言ったときだけ呼ぶ |
| `reject_action` | 人間が「いいえ」と言ったとき |
| `list_pending_approvals` | 未決の承認一覧 |
| `server_info` | バージョン・設定元・サンドボックス範囲 |

### 高レベルツール（15）— 通常はこちらを使う

`generate_motion` `generate_gesture_sequence` `generate_lipsync` `generate_camera_work`
`generate_lighting` `produce_script` `produce_pv` `stage_scene` `retarget_to_model`
`combine_motions` `sync_motion_to_music` `analyze_music` `check_motion_quality`
`cleanup_motion` `render_video`

### 低レベルツール（24）— 細かい制御が要るとき

`add_bone_keyframe` `add_morph_keyframe` `add_light_keyframes` `set_interpolation`
`set_light` `set_environment` `solve_ik_chain` `compute_gaze` `check_pose`
`filter_bones` `mirror_bone_names` `shift_frames` `delete_keyframes`
`convert_euler_quaternion` `normalize_name` `list_standard_bones` `list_easing_presets`
`register_external_parent` `assign_mme_effect` `read_motion` `read_model` `read_project`
`save_motion` ★ `update_project` ★

### アセット管理（8）

`build_asset_index` `search_assets` `list_assets` `resolve_asset_reference`
`inspect_asset` `asset_index_stats` `check_model_motion_compatibility` `find_motions_for_model`

### MMD実機操作（10）— Windows専用

`find_mmd_installation` `mmd_status` `launch_mmd` ★ `stop_mmd`
`send_mmd_command` `set_mmd_frame` `list_mmd_menus` `capture_mmd_screenshot`
`evaluate_screenshot` `vision_feedback_prompt`

★ = ユーザー承認が必要
Windows以外では実機操作ツールは `platform_supported: false` を返して安全に縮退します。

---

## CLIリファレンス

```bash
mmd-mcp setup           # 初回セットアップ（設定生成＋自動検出）
mmd-mcp serve           # MCPサーバー起動（stdio）
mmd-mcp doctor          # インストール診断
mmd-mcp index           # アセット索引を構築
mmd-mcp inspect FILE    # .vmd/.pmx/.pmm/.wav の中身をJSONで表示
mmd-mcp tools           # 全ツール一覧
mmd-mcp client-config   # クライアント登録用JSONを表示
```

> **注意：** `--config` は**グローバルオプション**です。サブコマンドより**前**に置いてください。
> ```bash
> mmd-mcp --config path/to/config.yaml setup   # ✅
> mmd-mcp setup --config path/to/config.yaml   # ❌ エラーになります
> ```

### よく使う組み合わせ

```bash
mmd-mcp setup -y --workspace ~/mmd-work --library ~/MMD/Model --fps 60
mmd-mcp inspect model.pmx -v          # ボーン・モーフ・IKの全リスト
mmd-mcp inspect song.wav              # BPMとビート位置
mmd-mcp index --full                  # 差分ではなく全再スキャン
mmd-mcp tools --json | jq '.count'    # → 64
mmd-mcp serve --transport sse --port 8765
```

`inspect` の出力はそのままJSONなので `jq` に流せます。
`index` も `{"run": {...}, "library": {...}}` の単一JSONを返します。

---

## 設定ファイル

`mmd-mcp setup` が9セクションすべてを含む `config.yaml` を生成します。
パスは `~`, `$VAR`, `%VAR%` を展開します。Windows絶対パスは非Windowsホストでは
自動的に無視されるので、**1つのファイルを全マシンで共有できます**。

| セクション | 内容 |
|-----------|------|
| `mmd` | MikuMikuDance.exe のパスと自動探索ルート |
| `workspace` | **書き込みサンドボックス。** ルート・拡張子許可リスト・サイズ上限 |
| `approval` | **承認ゲート。** 対象アクションとトークン有効期限 |
| `assets` | ライブラリルート・索引DB・サムネイル |
| `render` | FFmpegパス・コーデック・CRF・fps |
| `motion` | 既定fps・イージング・スムージング窓・キー間引き閾値 |
| `vision` | バックエンド・スクリーンショット保存先・反復回数上限 |
| `logging` | ログレベル・出力先・進捗通知 |
| `plugins` | 有効化と探索パス |

環境変数 `MMD_MCP_CONFIG` でも指定できます。

---

## MMDの落とし穴

実際に踏み抜きやすい順に。`get_mmd_guidelines("pitfalls")` で同じ内容が引けます。

| 症状 | 原因 | 対処 |
|------|------|------|
| 手足がバラバラに漂う | ポーズの一部のボーンしかキーを打っていない | **触ったボーンは毎ステップ全部打つ** |
| 脚の回転が完全に無視される | 足IKキーが存在すると足・ひざの直接回転は負ける | 足ＩＫ側を動かす |
| 顔のメッシュが裂ける | 口モーフの合計が1.0を超えた | `add_morph_keyframe` の既定クランプに任せる |
| 口がぐちゃぐちゃになる | 母音を開くとき他の4つをゼロにしていない | 同一フレームで明示的にゼロを打つ |
| .vmd を読んでも何も起きない | カメラ用をモデルに（または逆に）読み込んだ | カメラ・照明トラックへ |
| リターゲットしたら微妙にサイズが違う | `source_model` を渡していない | 両方の .pmx を指定する |
| プロジェクトが壊れた | .pmm を再シリアライズした | 長さ保存パッチのみ（本サーバーはこれしかしません） |
| 動画がカクつく／間延びする | MMDのAVI出力fpsと `render.fps` が不一致 | `config.yaml` を合わせる |
| 夕焼けがパッと切り替わる | 照明キーはベジェを持たず線形補間のみ | `generate_lighting` に細かくサンプリングさせる |
| ハイライトが白飛びする | RayMMD に AutoLuminous 等を重ねた | どちらか一方にする |

**ディスク容量：** 非圧縮AVIは1080p60で **10秒あたり約1GB** です。先に空き容量を確認してください。

---

## トラブルシューティング

### まず `mmd-mcp doctor`

Python本体・設定の読み込み元・サンドボックス範囲・依存の有無・FFmpeg・MMD・索引・
ツール数までまとめて診断します。**任意依存が無いだけなら終了コードは0**です
（CIゲートとして使えるように、本当に壊れているときだけ1を返します）。

### クライアントにツールが出てこない

1. `mmd-mcp tools --json` が 64 を返すか確認
2. `pip install "mmd-mcp-server[mcp]"` — SDKが無いと `serve` は起動できません
3. クライアント設定の `command` が実際に解決できるか（`which mmd-mcp`）
4. クライアントを再起動

### 「書き込みが拒否されました」

サンドボックスが正しく働いています。`server_info()` の `writable_roots` を確認し、
必要なら `config.yaml` の `workspace.extra_write_dirs` に追加してください。

### 承認トークンが通らない

トークンは**単回限り**です。`consume` された時点で消えます。
期限切れ（既定900秒）とサーバー再起動でも失効します。ツールを呼び直して新しいトークンを取得してください。
`list_pending_approvals()` で現在有効なものを確認できます。

### Windows以外でMMD操作ツールを呼んだ

`platform_supported: false` が返ります。異常ではありません。
生成系ツールはすべて動くので、.vmd を作ってWindowsへ持っていってください。

### BPMが半分／倍で検出される

ビート検出はオクターブ違いに落ちることがあります（120BPMが60や240になる）。
`analyze_music` の結果を確認し、必要なら手動で指定してください。

### エラーの `category` を見る

失敗した戻り値には必ず `category` が付きます。**どこを直すべきかがこれで決まります。**

| category | 意味 | 直すのは |
|---|---|---|
| `bad_argument` | 引数の型・範囲・プリセット名が違う | LLM（呼び直せば直る） |
| `not_found` | 指定したファイルが無い | LLM（`search_assets()` で探す） |
| `security` | ワークスペース外への書き込み | ユーザー（`config.yaml`） |
| `setup` | FFmpeg未導入 / MMD未起動 / pywin32無し | **ユーザー**（導入・起動が必要） |
| `unsupported` | Windows専用ツールを他OSで呼んだ | 誰も。仕様どおり |
| `internal` | 想定外の例外。`traceback` が付きます | **これだけがバグ報告の対象** |

`setup` と `internal` の区別は意図的です。「FFmpegが入っていない」は新規インストール直後の
ごく普通の状態でバグではありません。`internal` かつ `traceback` が付いているものだけ
Issueに貼ってください。

---

## 開発とテスト

```bash
pip install -e ".[dev]"
pytest                        # 1,692件（e2eは自動スキップ）
pytest tests/unit -q
ruff check mmd_mcp tests
```

### テストの方針

- **単体テスト 1,692件** — MCP SDK なし・MMD なし・Windows なしで全部通ります
- **モック** — 偽のpywin32バックエンド、偽MMDアプリ、偽ポーズ検出器、
  合成 PMX/PMM/VMD/WAV ビルダー
- **e2eテスト 17件** — 実機MMD必須。**明示的にオプトインしないと動きません**

```bash
# 実機テスト（キー入力とマウス操作を実際に発生させます）
MMD_MCP_E2E=1 pytest tests/e2e -v
```

e2eが既定でスキップなのは安全のためです。これらはフォーカス中のウィンドウに
キーストロークを叩き込むので、うっかり `pytest` を叩いただけで走ってはいけません。

うち8件はMMD不要でどこでも走り、`e2e_output/` に**実際に読み込める .vmd** と
`REVIEW.json`（どのトラックに読むかの手順書）を残します。
「MMDが空のモーションとして読んでしまう」類のバグは、モックでは絶対に検出できません。

### プラグイン

`plugins/base_plugin.py` を継承すればツールを追加できます。フック10種。
コアツールと同名のツールは**シャドウできません**（承認ゲートを迂回するプラグインを防ぐため）。

---

## ライセンス

MIT

MikuMikuDance は樋口優氏の著作物です。本プロジェクトは非公式なサードパーティ製ツールであり、
MMD本体を再配布するものではありません。モデル・モーション等のアセットは、
それぞれの配布規約に従ってご利用ください。

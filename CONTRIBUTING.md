# CONTRIBUTING — マルチAI協調開発ガイド

このプロジェクトは、**複数のAIエージェント（Antigravity / Claude / Cursor / ChatGPT /
GitHub Copilot）と人間が、それぞれ別のモジュールを同時に実装・拡張する**ことを前提に
設計されています。

そのため、通常のOSSより「境界」に関するルールが厳しめです。
逆に言うと、**境界さえ守ればどのモジュールを誰が書き換えても壊れません。**

---

## 目次

- [大原則：3つだけ](#大原則3つだけ)
- [アーキテクチャと依存方向](#アーキテクチャと依存方向)
- [モジュール担当表](#モジュール担当表)
- [絶対に破ってはいけない規約](#絶対に破ってはいけない規約)
- [テストの書き方](#テストの書き方)
- [新しいツールを追加する](#新しいツールを追加する)
- [プラグインで拡張する](#プラグインで拡張する)
- [コーディングスタイル](#コーディングスタイル)
- [PRの出し方](#prの出し方)
- [AIエージェントへの指示テンプレート](#aiエージェントへの指示テンプレート)

---

## 大原則：3つだけ

1. **依存は左から右へ。逆流させない。**
2. **ファイル書き込みとプロセス起動は、必ず `security.py` を通す。**
3. **触ったモジュールのテストを書く。全部通してからPRを出す。**

---

## アーキテクチャと依存方向

```
parsers/  ──▶  core/  ──▶  mcp_tools/  ──▶  main.py
                 ▲
                 │
   win32_gui/, audio_sync/, asset_manager/, plugins/
```

**依存は必ず左から右**です。

| レイヤー | 依存してよい相手 | 責務 |
|---------|----------------|------|
| `parsers/` | 標準ライブラリ、numpy のみ | .vmd/.pmx/.pmm のバイナリ入出力 |
| `core/` | `parsers/` | 3D数学・IK・モーション構築・カメラ・照明・物理判定 |
| `audio_sync/` | `parsers/`, `core/` | BPM解析・リップシンク |
| `asset_manager/` | `parsers/` | 索引・検索・互換性判定 |
| `win32_gui/` | 標準ライブラリ | MMD実機操作・画面評価 |
| `mcp_tools/` | 上記すべて | LLM向けのツール層（辞書を返すだけ） |
| `main.py` | `mcp_tools/` | MCPサーバー・メタツール |

**やってはいけないこと：**

```python
# ❌ parsers/ が core/ を import する
# ❌ core/ が mcp_tools/ を import する
# ❌ core/ が「ユーザーに承認を求める」
```

`core/` は**純粋関数の集まり**であるべきです。承認もI/Oも `mcp_tools/` の仕事です。
この一方向性が守られている限り、AさんのAIが `core/ik_solver.py` を全面書き換えしても
BさんのAIが書いた `audio_sync/lip_sync.py` は影響を受けません。

---

## モジュール担当表

並行作業するときの分割単位です。同じ行を2人（2AI）で同時に触らないでください。

| # | モジュール | 仕様書対応 | 状態 |
|---|-----------|-----------|------|
| 1 | `parsers/vmd_parser.py` | — | ✅ 完了・テスト済 |
| 2 | `parsers/pmx_parser.py` | — | ✅ 完了・テスト済 |
| 3 | `parsers/pmm_parser.py` | 4.4 | ✅ 完了・テスト済 |
| 4 | `core/math_3d.py` | 4.1 | ✅ 完了・テスト済 |
| 5 | `core/ik_solver.py` | 4.1 / 4.3 | ✅ 完了・テスト済 |
| 6 | `core/retarget.py` | 4.1 | ✅ 完了・テスト済 |
| 7 | `core/motion_builder.py` | 4.1 | ✅ 完了・テスト済 |
| 8 | `core/collision.py` | 4.4 | ✅ 完了・テスト済 |
| 9 | `core/camera.py` | 4.3 | ✅ 完了・テスト済 |
| 10 | `core/lighting.py` | 4.4 | ✅ 完了・テスト済 |
| 11 | `core/scene.py` | 4.3 | ✅ 完了・テスト済 |
| 12 | `core/render.py` | 4.4 | ✅ 完了・テスト済 |
| 13 | `audio_sync/bpm_analyzer.py` | 4.3 | ✅ 完了・テスト済 |
| 14 | `audio_sync/lip_sync.py` | 4.2 | ✅ 完了・テスト済 |
| 15 | `asset_manager/` | 5 | ✅ 完了・テスト済 |
| 16 | `win32_gui/` | 1 / 4.5 | ✅ 完了・モックテスト済 |
| 17 | `mcp_tools/` | 全体 | ✅ 完了・テスト済 |
| 18 | `plugins/` | 6 | ✅ 完了・テスト済 |
| 19 | ビジョン自動調整ループ | 4.5 | ⬜ 未実装 |

**未実装（#19）：** `vision.max_feedback_iterations` に従って
「スクリーンショット → 評価 → カメラ修正 → 再評価」を自動で回すループ。
現状は評価と提案までで、反復適用は繋がっていません。

---

## 絶対に破ってはいけない規約

### 1. I/O は必ず `security.py` を通す

```python
# ❌ 絶対にダメ
with open(path, "wb") as f:
    f.write(data)

# ✅ 正しい
from ..security import safe_write_bytes
safe_write_bytes(path, data)
```

`ensure_readable()` / `ensure_writable()` / `safe_write_bytes()` を使ってください。
「信頼できる内部パスだから」という例外はありません。

### 2. 危険な操作には承認ゲートを立てる

```python
from ..security import get_approval_manager

get_approval_manager().guard(
    "file_write",
    f"{path.name} に {count} キーを保存します",
    approval_token=approval_token,
    path=str(path), keys=count, overwrites=path.exists(),
)
```

`summary` は**人間が読んで判断できる文**にしてください。
`details` には「何を・どこに・どれだけ・上書きするか」を必ず入れます。
「書き込みますか？」だけでは同意になりません。

### 3. ツールは辞書を返す。例外を投げない

MCPツール層（`mcp_tools/`）の関数は、**必ず** `dict` を返します。3形態だけです。

```python
{"ok": True,  ...}                                    # 成功
{"ok": False, "error": "...", "hint": "..."}          # 失敗（hintは必須）
{"status": "approval_required", "approval_token": ...} # 承認待ち
```

`_common.tool_result` デコレータが例外を上記に変換します。
`hint` は「LLMが次に何をすればいいか」を書いてください。
`error` だけだとモデルは同じ失敗を繰り返します。

失敗には `category` も付きます。**「誰が直すのか」で選んでください。**

| category | 直すのは | 例 |
|---|---|---|
| `bad_argument` | LLM | 範囲外のフレーム番号、知らないプリセット名 |
| `not_found` | LLM | 指定した .pmx が無い |
| `security` | ユーザー（設定） | ワークスペース外への書き込み |
| `setup` | ユーザー（環境） | FFmpeg未導入、MMD未起動、pywin32無し |
| `unsupported` | 誰も | Windows専用ツールをLinuxで呼んだ |
| `internal` | **我々（バグ）** | 想定外の例外。`traceback` が付く |

環境不足を `internal` にしないでください。「FFmpegが入っていない」は
インストール直後のごく普通の状態です。バグとして報告させると、
ユーザーが1コマンドで直せる問題をモデルが延々とリトライします。
新しい環境系例外を足したら `_common._SETUP_HINTS` にヒントを登録してください。

### 4. 推測せず、訊く

アセット名が曖昧なら `resolve_asset_reference()` が候補を返します。
**勝手に1つ選ばないでください。** ユーザーの明示的な指示は検索結果より常に優先されます。

### 5. .pmm は長さ保存パッチのみ

`.pmm` は非公開フォーマットです。再シリアライズすると壊れます。
**バイト長を変えないパッチ**だけを、**必ずバックアップを取ってから**適用してください。

### 6. 物理演算はMMDが正

破綻を検出しても勝手に直さないでください。`propose_corrections()` で**提案**を返し、
`pose_fix` ゲートを通してユーザーが承認したときだけ適用します。

---

## テストの書き方

### 基本

```bash
pytest                    # 全部（e2eは自動スキップ）
pytest tests/unit -q
pytest tests/unit/test_camera.py -v
MMD_MCP_E2E=1 pytest tests/e2e    # 実機テスト（要Windows+MMD）
```

**単体テストは MCP SDK なし・MMD なし・Windows なしで通ること。** 例外はありません。

### テスト名は「何が保証されるか」を書く

```python
# ❌ test_save_motion_2
# ✅ test_the_prompt_warns_when_an_existing_file_would_be_overwritten
```

### docstring に「なぜそれが問題か」を書く

これが一番大事です。3ヶ月後の別のAIが、そのテストを消していいか判断できるように。

```python
def test_a_non_positive_camera_request_is_rejected(self):
    """Regression: a zero-length request used to succeed with zero keys.

    That is the worst possible outcome -- ok: true plus an empty camera
    track, so the LLM saves a .vmd that loads into MMD and does nothing,
    with no error anywhere to explain why.
    """
```

### 落とし穴（実際に踏んだもの）

| 罠 | 正解 |
|----|------|
| モーフ名は **15バイト固定**。長い日本語名は切り捨てられる | テストでは `架空モーフ` のような短い名前を使う |
| `EASING_PRESETS["linear"]` は `(20,20,107,107)` | 対角線上なので数学的に線形。**バイト値ではなく挙動を検証する** |
| `bezier_evaluate(x1,y1,x2,y2,t)` — **制御点が先、tが最後** | 逆にすると黙って1.0を返す |
| `VmdMotion.sort()` は `(name, frame)` 順 | frame順ではない |
| `VmdMotion.bone_names` は**プロパティ**、`PmxModel.bone_names()` は**メソッド** | 混同しやすい |
| サンドボックスは素の `tmp_path` からの読み込みを拒否する | `workspace.root`（書込可）か `library_roots[0]`（読取専用）に置く |
| `hash()` はプロセスごとに変わる | ディスクキャッシュのキーには `hashlib.blake2b` |
| ビート検出はオクターブ違いに落ちる | {60,120,240} の族で許容幅を持って検証 |
| `--config` はグローバルフラグ | サブコマンドより前に置く |
| `MMDNotFoundError` は `FileNotFoundError` のサブクラス | `except` の順番で拾われ方が変わる。新しい例外を足したら `_setup_error_types()` の位置を確認 |

---

## 新しいツールを追加する

1. 適切な層に関数を書く（高レベル＝意図で呼べるもの、低レベル＝細かい制御）
2. `@tool_result` を付ける
3. docstring の**1行目**がクライアントに表示される説明になります。必ず書く
4. モジュール末尾の `HIGH_LEVEL_TOOLS` / `LOW_LEVEL_TOOLS` 等の辞書に登録
5. プリセット名を受け取るなら `list_capabilities()` にも載せる
6. テストを書く

```python
@tool_result
def generate_something(style: str = "default", *, seed: int | None = None) -> dict:
    """Generate a something in the given style.

    Longer explanation for the model: when to reach for this, what it
    returns, and what it does NOT do.
    """
    if style not in STYLES:
        raise ToolError(
            f"unknown style {style!r}",
            hint=f"Available: {', '.join(sorted(STYLES))}",
        )
    ...
    return {"handle": handle, "frames": n}
```

`list_capabilities()` が宣伝する語彙と、実装が受け付ける語彙が**食い違うと最悪**です。
LLMは一覧から選んだのに失敗し、自分の読み間違いかサーバーのバグか判断できません。
`tests/unit/test_server.py` がこの一致を自動検証しているので、辞書に載せ忘れると落ちます。

---

## プラグインで拡張する

コアを触らずにツールを足せます。

```python
from mmd_mcp.plugins import MMDPlugin, tool, hook

class MyPlugin(MMDPlugin):
    name = "my-plugin"
    version = "1.0.0"

    @tool
    def my_custom_tool(self, arg: str) -> dict:
        """One-line description shown to the model."""
        return {"ok": True, "result": arg}

    @hook("after_motion_generated")
    def tweak(self, motion):
        return motion
```

`config.yaml` の `plugins.search_paths` に置けば自動で読み込まれます。フックは10種類。

**コアツールと同名のツールは登録できません。** シャドウを許すと、
`save_motion` を差し替えて承認ゲートを迂回するプラグインが書けてしまうためです。

---

## コーディングスタイル

```bash
ruff check mmd_mcp tests
```

- 行長 100
- `from __future__ import annotations` を先頭に
- 型ヒントは必須（`Any` はできるだけ避ける）
- コメントは**「なぜ」**を書く。「何を」はコードが語ります
- 日本語のボーン名・モーフ名はそのまま書いてよい（`ensure_ascii=False` で出力しています）

---

## PRの出し方

1. `genspark_ai_developer` などの作業ブランチで作業
2. **変更したら即コミット。** メッセージは `type(scope): description`
3. `pytest` を全部通す
4. `git fetch origin main && git rebase origin/main`
5. コンフリクトはリモート側を優先して解決
6. コミットを1つにまとめる（`git reset --soft HEAD~N && git commit`）
7. PRを作成し、**何を・なぜ変えたか**を書く

### コミットメッセージの例

```
fix(security): name approve_action, not approve_pending_action

how_to_proceed ships in every approval payload and named a tool that does
not exist, stranding all five gated actions behind a tool-not-found error.
```

**バグを直したら、そのバグを再現する回帰テストを必ず添えてください。**
「なぜそれが問題だったか」をテストの docstring に書けば、次のAIが同じ穴を掘りません。

---

## AIエージェントへの指示テンプレート

別のAIにモジュールを任せるときは、これをそのまま渡してください。

```
リポジトリ: mmd-mcp-server（MikuMikuDance MCPサーバー）
担当モジュール: mmd_mcp/<module>.py

先に読むもの:
  - README.md（全体像と機能）
  - CONTRIBUTING.md（この文書。特に「絶対に破ってはいけない規約」）
  - mmd_mcp/__init__.py（レイヤー依存の契約）

守ること:
  1. 依存方向を逆流させない（parsers → core → mcp_tools → main）
  2. ファイル書き込みは security.py 経由のみ
  3. 危険な操作は approval manager の guard() を通す
  4. mcp_tools/ の関数は必ず dict を返す（例外を投げない）
  5. 触ったモジュールの単体テストを書く
  6. MCP SDK なし・Windows なしで pytest が全部通ること

完了条件:
  - pytest が全件パス
  - ruff check が通る
  - 新しいプリセット名を足したなら list_capabilities() にも登録
```

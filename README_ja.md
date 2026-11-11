# ComfyUI-WeightFerry

<img src="assets/logo.png" width="128" alt="WeightFerry のロゴ: モデルの層を積んで波を渡る船" align="right">

[English](README.md) | 日本語 — 作者: [nyanmi-1828](https://github.com/nyanmi-1828)

**VRAM に収まらない拡散モデルを、ComfyUI 自身の計算のまま、ComfyUI の中で動かします。** VRAM が 2〜8GB の GPU の人、または VRAM より大きいモデルを動かしたい人向けです。モデルのブロックはシステムの RAM（または SSD）に置き、計算する直前に GPU へ送ります。送るのは前のブロックの計算と重ねて行います。

## 目的から選ぶ

| やりたいこと | 最初にすること | 検索するノード名 |
|---|---|---|
| 拡散モデルの VRAM 不足を減らす | モデル読込・LoRA の後ろへ一つ置く | **WeightFerry · Memory Saver (Auto)**（`WeightFerryMemoryAuto`） |
| 対応する演算融合を使う | インストール・再起動後に対応条件を確認 | 自動融合には原則追加ノード不要 |
| テキスト処理のメモリ不足へ対処 | 別の [CLIP 用の説明](docs/USAGE_ja.md#テキストエンコーダーweightferrystreaming)へ | Text Encoder Layer Streaming **または** CLIP Text Encode (Streamed LLM) |
| メモリ上限や転送方法を指定 | [詳細設定](docs/USAGE_ja.md#詳細なメモリ設定)へ | DiT Layer Streaming (Advanced / 詳細) |
| 画質の変化を許容して計算量を減らす | 出力への影響を読んで必要な場合だけ追加 | TaylorSeer / CFG Early-Stop（[使い方](docs/USAGE_ja.md)） |

演算融合はパッケージ読込時に登録し、GPU・ライブラリ・モデル・shape 等の対応条件を満たす場合に適用します。
省VRAMノードは必須ではありません。Auto ノードは Loader の精度と現在の attention を維持し、bf16 を INT8 に変換しません。
ノードの表示が示すのは**メモリ管理**であり、演算融合が実際に動いた証拠ではありません。

## 注意

読み込むと TF32 がオンになります（厳密な float32 の計算とはわずかに異なります）。
Anima / Cosmos-Predict2 の対応するブロック融合や GGUF 最適化も登録します。
簡単ノードを `ComfyUI standard` にしても、これらの全体設定は解除しません。
[全体への影響](docs/USAGE_ja.md#このパッケージが全体に与える影響)を確認してください。

## 必要なもの

* **GPU**: NVIDIA。Ada（RTX 40 番台、L4）で動作を確認しています。
* **ComfyUI**: 既存ストリーミングノードの対象は 0.38.0 以降。新しい Auto ノード・状態イベントはローカルの
  **0.43.0** を基準に実装しています。これを古い frontend の動作保証とはしていません。
* **RAM**: モデルのファイルの大きさ + 数 GB が目安（Anima は 16GB で足ります）。足りないときは [使い方](docs/USAGE_ja.md#最小構成-コンソールの表示と補足) の SSD のキャッシュを参照。
* **OS**: Windows 11 または Linux。
* **任意**: [SageAttention](https://github.com/thu-ml/SageAttention)、Triton（Windows では `triton-windows`。ブロックの融合に使う）。

## 入れ方

この GitHub 版には `WeightFerryMemoryAuto` が含まれます。新ノードを使う場合は下記の手動インストール、
または既存フォルダで GitHub の更新を取得し、ComfyUI を再起動してください。
Manager / Registry の配布版は更新時期が異なり、新ノードを含むとは限りません。

手動で入れる場合:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nyanmi-1828/ComfyUI-WeightFerry
```

ComfyUI を再起動し、ブラウザーのページも再読込します。ノード検索で **WeightFerry** を検索してください。
アンインストールはフォルダを消して再起動します。

## 最小構成（VRAM が少ないとき）

1. いつも通り拡散モデルを読み込み（Load Diffusion Model / Load Checkpoint / Unet Loader (GGUF)）、続けて LoRA を読み込む。
2. KSampler の **MODEL** 入力の直前へ **WeightFerry · Memory Saver (Auto)** を置き、`memory_mode` は `Auto` のままにします。

   ```
   モデル読込 →（LoRA・使う場合）→ WeightFerry · Memory Saver (Auto) → KSampler
   ```

3. CLIP・CONDITIONING・LATENT・VAE の線は通常のままです。テキスト用ストリーミングは必要なときだけ、別の方法を一つ選びます。
4. 生成してノードの状態を確認します。**使い方**は同梱のヘルプ、**詳細設定**は同梱の短い詳細設定ガイドを開きます。
   コンソールにも node ID・実行 ID・設定世代・理由を記録します。[詳しい使い方](docs/USAGE_ja.md)。

[簡単な Anima の例](examples/anima_memory_auto.json)は公式 base モデルと短い風景の prompt、通常の CLIP Text Encode / KSampler を使います。
TaylorSeer・CFG Early-Stop・attention 切替は加えません。[必要ファイルと設定](examples/README_ja.md#簡単なautoの例)を確認してください。
既存の大きいサンプルは、それぞれ独自の設定を持っています。

## 状態表示の読み方

| 表示 | 分かっていること |
|---|---|
| 未実行・今回の実行待ち | 今回の実績はまだありません |
| 設定済み・モデル実行待ち | ストリーミング登録済みで、モデルの実行は未確認です |
| 省VRAMを適用・モデル実行確認 | ストリーミング経路の forward が戻りました。生成全体の完了は別の行です |
| ストリーミング不要 | 自動設定の段階で、追加のストリーミングを使わないと判定しました |
| ComfyUI標準 | このノードの管理を解除しました。上流ノード・全体設定は維持します |
| 上流の省VRAM設定を維持 | 同じ MODEL 線の上流で別の省VRAMノードが設定済みです |
| 対象外・標準処理 | 対応する CUDA / ブロック構成ではありません。理由はコンソールへ |
| キャッシュ・実行取消・実行失敗 | 今回正常に適用されたとは判断しません |

キュー開始・再接続・設定や接続の変更・workflow 読込時に前回の表示を解除します。
キャッシュしたモデルでも新たなストリーミング forward を確認できれば、今回の実績を表示します。
キャッシュしたノードだけでは再実行の証拠にしません。`ComfyUI standard` は全量 GPU 常駐やパッケージ全機能オフの指定ではありません。
詳細ノード・別 MODEL 枝・起動引数・環境変数は、それぞれ既存の作用を保ちます。
詳細設定のメモリ上限は ComfyUI のロードや VAE にも作用し、MODEL 一枝専用ではありません。

## 同じ画像になる範囲・困ったとき

後述のモデル表と[実測結果](docs/USAGE_ja.md#実測の結果)は検証した条件の記録であり、全 GPU・精度・機能の組み合わせの保証ではありません。
SageAttention・TF32・TaylorSeer・CFG Early-Stop・sampler / scheduler の変更は別に比較します。
活性ストリーミング・VAE 分割・float16 拡大には、それぞれ記録した数値差があります。

| 症状 | 次にすること |
|---|---|
| ノードがない | 再起動・ブラウザー再読込後、版と起動エラーを確認 |
| 対象外と出る | コンソールの理由と動作確認済みモデルを確認 |
| メモリが変わらない | 自動判定で収まる場合の「ストリーミング不要」は正常 |
| OOM | MODEL・CLIP・VAE のどこで失敗したかを確認し、[対応する対処](docs/USAGE_ja.md#困ったとき)へ |
| 初回だけ遅い | 読込後の最初は重みを RAM へ確保するため、同条件のウォーム実行で比較 |

## ノード

全ノード表・詳細設定・画質への影響は[使い方](docs/USAGE_ja.md#ノード全文の表)へ。

## 実測の概要

* **小さい GPU で大きいモデル。** Cosmos-Predict2 **14B**（fp8）が、8GB の RTX 4060 で VRAM **約 3GB** で動きます。ComfyUI 標準で動かしたときのピーク 7GB に対して、速さはほぼ同じです。Qwen-Image **20B** は 3.3GB。
* **出力を比較済み。** 検証した重みストリーミング経路には、同じモデルを ComfyUI 標準で動かした結果との**ビット一致**の記録があります。活性ストリーミングを使った低 VRAM の通しの実行は、わずかに違います（LPIPS 約 0.008）。Ultimate SD Upscale+ の中の拡大モデルの float16（既定）も、画素をわずかに変えます（LPIPS 0.012）。
* **VRAM が厳しいときに速い。** VRAM の上限 2GB で、Anima は ComfyUI の Dynamic VRAM より **1.65 倍**速く、GGUF の Wan 2.1 14B は上限 4GB で ComfyUI-GGUF 単体より **1.7 倍**速く動きます（RTX 4060）。Wan 2.1・Z-Image・Lumina 2（Colab L4、上限 4GB）は Dynamic VRAM と ±7% 以内です。

特徴の全文とすべての実測: [詳しい実測結果](docs/USAGE_ja.md#実測の結果)。

## 動作確認済みモデル

この表と実測値は既存機能の検証記録です。新しい Auto ノードを含む全モデル・全精度・全 GPU の再検証を示すものではありません。

新しい Auto ノードの回帰チェックは [tests/README.md](tests/README.md) を参照してください。CPU の依存 stub と frontend の mock を使う検証で、公開版の GPU 生成・ComfyUI API・実ブラウザー描画の確認とは区別します。

| モデル | 確認したこと |
|---|---|
| **Anima**（Cosmos-Predict2 2B 系） | 既存ノードの検証。VRAM 8GB と、上限 4GB / 2GB |
| Cosmos-Predict2 **14B**、Qwen-Image **20B** | ストリーミング、ビット一致（RTX 4060 8GB、RAM 32GB） |
| Wan 2.1 T2V 14B、Z-Image Turbo、Lumina Image 2.0 | ストリーミング、ビット一致（Colab L4、VRAM の上限 4GB / 2GB）。Wan は画像（1 フレーム） |
| GGUF のモデル（ComfyUI-GGUF）: Wan 2.1 14B、Cosmos-Predict2 14B | ストリーミング、ビット一致（LoRA ありも） |
| テキストエンコーダー: Qwen3 0.6B、Qwen2.5-VL 7B、T5-XXL | ストリーミング、ビット一致 |

ほかの DiT（Flux、SD3、動画）は未確認です。U-Net のモデル（SDXL、SD 1.5）はストリーミング対象外です。

## ドキュメント

* [使い方と技術資料](docs/USAGE_ja.md) — 全ノード・設定・実測・全体への影響・困ったとき・変換ツール
* [環境変数一覧](docs/ENVIRONMENT.md) — 英語。既存の環境変数は引き続き利用できます
* [例のワークフロー](examples/README_ja.md) — 必要なモデルファイルと設定
* [他のコードとライセンス](THIRD_PARTY_NOTICES.md)

## ライセンス

パッケージ**全体**は **GNU GPL v3** で配布します（[LICENSE](LICENSE)）。GPL-3.0 のプロジェクトを元にしたファイルが入っているためです。その中で:

* ほかのプロジェクトを元にしたファイルは、元のライセンスのままです（ComfyUI / TaylorSeer / loraPatch / Ultimate SD Upscale〔ssitu・Coyote-A〕由来は GPL-3.0、NVIDIA Cosmos / ComfyUI-GGUF 由来は Apache-2.0。ComfyUI-Anima-TeaCache 由来の部分〔Apache-2.0〕は GPL-3.0 の TaylorSeer のファイルの中にある）。どのライセンスかは各ファイルの 1 行目に書いてあります。
* このプロジェクトのコード: **MIT-0** — それだけを取り出せば、何に使っても構いません。条件はありません。役に立ったら、このプロジェクトのことを書いてもらえるとうれしいですが、義務ではありません。
* 例のワークフロー（[examples/](examples/)）とロゴ（[assets/](assets/)）も **MIT-0** です。

詳しくは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

> 位置づけ: 1 人で進めている研究プロジェクトです。

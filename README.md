# MiniMax-H3-Image for Forge Neo

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
![Status](https://img.shields.io/badge/Status-MiniMax--H3--Image_tested-brightgreen)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

An extension for [Stable Diffusion WebUI Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) that runs MiniMax's [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) for text-to-image and editing, with the checkpoint selector, presets and Generate button you already know. It also runs Pruna's [P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy), which this extension was first written for, and accepts P-H3-Image's small text encoder in place of MiniMax's 32B one.

> [!Note]
> **A personal note and recommendation, after testing both models on an RTX 5090.** MiniMax-H3-Image supersedes P-H3-Image. With the same prompt, seeds and text encoder, MiniMax-H3-Image wrote the requested numbers correctly in every picture, followed the described poses more closely and gave less fine grain. P-H3-Image dropped or misspelled a number in 5 of 16 pictures and added more garbled signs.
>
> **The part of P-H3-Image that is still worth having is its text encoder.** At 5 GB in INT8 against 27 GB, it stands in for the 32B H3 encoder, and MiniMax-H3-Image follows it well. All my MiniMax-H3-Image tests used it. It is marked experimental because MiniMax did not train the checkpoint with it.
>
> P-H3-Image stays supported. It is still a good **edit-and-upscale** model: in edit mode it does 8 MP and more without running out of memory, in 8 steps, in seconds.
>
> **Use a sampler that adds fresh noise at each step.** MiniMax's reference recipe, Euler with Simple at 6 steps, leaves speckle below about 9 MP, in ComfyUI too, and at 16 MP clumped, painterly texture, like a small sensor with heavy noise reduction. On the same six sigmas, the **H3-Image LCM** sampler (the default) is smooth and clean at every size I tried, and **Euler a** is clean with crisper detail; see [Settings](#settings). Generate at about 16 MP for the most detail, and try P-H3-Image's VAE in place of MiniMax's for finer texture. **Still untested:** MiniMax-H3-Image's edit mode, and the stock MiniMax H3 checkpoint with Pruna's P-H3-Image LoRA.
>
> The repository keeps its old name for now.
>
> This is a fork of [minimax-h3-forge-neo](https://github.com/eduardoabreu81/minimax-h3-forge-neo) with everything video and audio removed: no clips, no sound, no FFmpeg, no keyframes, guides or motion control. The extension needs an up-to-date **Forge Neo** (the `neo` branch, with comfy-kitchen 0.2.37 or later). On an older version it stays disabled and tells you so in the console; Forge Neo itself keeps working as usual.

## What it does

- **MiniMax-H3-Image**, MiniMax's image model: text-to-image and edits with up to 16 pictures, 4 to 20 MP, in 6 steps with no CFG, on MiniMax's own sigma grid with a sampler made for it. Select its checkpoint, the H3 text encoder and its VAE, and pick the **MiniMax-H3-Image** UI preset.
- **P-H3-Image's text encoder and VAE with MiniMax-H3-Image** (experimental): the text encoder takes 3.6 to 9.1 GB in place of 27 GB; the VAE decodes the same latents with cleaner fine texture. Select either like any other module.
- **Molmo2-8B as the text encoder of MiniMax-H3-Image** (experimental): 7.2 or 9.3 GB in INT8, behind a community projection file that turns its states into the conditioning H3 reads.
- **P-H3-Image text-to-image** at 8 MP in 8 steps, no CFG, with Pruna's own schedule: select the P-H3-Image checkpoint, text encoder and VAE, pick the **P-H3-Image** UI preset and generate.
- **P-H3-Image edits** in img2img: the input image is `<Picture 1>`, the ImageStitch Integrated gallery holds up to 7 references, and the prompt names them.
- **Forge's image tools with MiniMax-H3-Image**: Hires. fix, inpainting (also as a masked edit), the latent upscale resize mode, variation seed, seed resize and Batch Size above 1, on Forge's own image latent (see [Plain latent](#plain-latent)).
- **Forge's own machinery**: its loader, samplers, memory management, quantized formats (int8, w4a8, w6a8, fp8, GGUF) and LoRA handling. Nothing is installed into Forge's Python environment.

A generation is one latent frame, decoded as a picture. P-H3-Image's checkpoint has the audio-video layout of MiniMax H3, so it also gets the two-step audio stub it expects, sampled with the picture and never decoded, in one packed latent; MiniMax-H3-Image has no audio stream at all and samples Forge's own image latent. The video VAE and the audio VAE of MiniMax H3 are not used, and are refused if selected.

## Installation

1. In Forge Neo, open **Extensions → Install from URL**.
2. Paste `https://github.com/aoleg/pruna-P-H3-Image-forge-neo`, click **Install** and restart the WebUI.
3. Check the console at startup for `[MiniMax H3] native backend enabled`.
4. Download one set of model files below.

### MiniMax-H3-Image

Files from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image).

| Part | File | Size | Folder |
| --- | --- | ---: | --- |
| Checkpoint | `diffusion_models/minimax_h3_image_pruned_bf16`, `_int8_convrot` or `_w4a8` | 40.2 / 21.0 / 12.6 GB | `models/Stable-diffusion` |
| Text encoder | `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot` (the MiniMax H3 text encoder; Merserk's INT4 and unsloth's GGUF work too) | 27.1 GB | `models/text_encoder` |
| VAE | `vae/minimax_h3_image_vae_fp16` | 1.2 GB | `models/VAE` |

The checkpoint is the H3 DiT without the audio layers, with six output heads, one per step of MiniMax's own 6-step schedule: CFG 1, no negative prompt. It works from about 4 MP to 20 MP and is best around 16 MP (4096×4096, 4736×3552, 5024×3360, 5472×3072, 6272×2688 and their portrait forms); ComfyUI's node defaults to 2048×2048.

The checkpoint asks for comfy-kitchen's INT8 attention, which ComfyUI then uses; in Forge Neo that is the `--use-ck-attention` launch flag. Without it the model runs on Forge's default attention, slower and with more VRAM at these sizes.

The DiT block runs on comfy-kitchen's fused kernels, as Forge Neo's FIBO 2 and MOSS-Image ports do: each modulated RMSNorm is one `rms_adaln` pass with the norm weight folded into the scale, and SwiGLU is folded into the `fc2` INT8 ConvRot matmul. The q/k norms with RoPE and the gated residuals were fused already. This needs CUDA and a bf16 or float32 compute dtype, and a layer under an on-the-fly LoRA keeps its own path. The gain is small, because attention and the INT8 matmuls take over 90% of a block at 16 MP. On an RTX 5090 with random INT8 weights, a 16 MP block took 47.4 ms before and 45.1 ms after with `--use-ck-attention`, and 68.3 ms before and 66.1 ms after without it. **Settings → MiniMax H3 → [H3] Fused kernels** (on by default) turns it off for comparisons, and the console names the active path.

**Experimental:** P-H3-Image's much smaller text encoder (`p-h3-image_text_encoder_*`, 3.6 to 9.1 GB) is accepted in place of the 32B one. Pruna distilled it to stand in for the H3 encoder, and there are reports that MiniMax-H3-Image follows it, but the checkpoint was not trained with it. The console, the panel and the infotext mark such a generation as experimental. Sampling and sizes stay MiniMax-H3-Image's.

**Experimental:** Molmo2-8B is accepted in place of the 32B text encoder too. Molmo2's language model is Qwen3-8B, and H3 cannot read its states as they are: a separate **projection** file converts the 4096-wide state after layer 24 into the 5120-wide conditioning the 32B encoder gives for the same prompt. You need both files:

| Part | File | Size |
| --- | --- | ---: |
| Text encoder | `molmo2_8b_int8_convrot.safetensors` from [Alissonerdx/Molmo2-8B-Minimax-H3](https://huggingface.co/Alissonerdx/Molmo2-8B-Minimax-H3) (all 36 layers), or the copy cut after layer 25 in `int8-l25` of [KalponicStudio/Molmo2-8B-H3Encoder-Ojon](https://huggingface.co/KalponicStudio/Molmo2-8B-H3Encoder-Ojon) | 9.3 / 7.2 GB |
| Projection | `projections/molmo2-8b-h3-tap24-phaseb-pilot.safetensors` from the first repository | 0.3 GB |

Put the projection in the same folder as the text encoder and select the text encoder under **VAE / Text Encoder**: the extension finds the projection by its tensors, whatever either file is called. If the folder holds more than one projection, select the one to use next to the text encoder. Only the first 24 layers run, so both text encoder files give exactly the same conditioning, and the smaller one loses nothing. The encoder takes 7.3 GB of VRAM against 27 GB and loads in about 2 seconds against 20.

The projection is a fit, not the 32B encoder: its author calls it a pilot. On three test prompts the projected tokens had a mean cosine of 0.82 to 0.90 with the 32B encoder's, and the first token matched exactly. Expect a different picture from the same seed. Molmo2 reads text only here: in an edit, each picture still reaches the model as a latent, but the text encoder gets its `Picture 1:` label and not the picture. The Q6_K GGUF of the second repository is for stable-diffusion.cpp and is not accepted.

**Experimental:** P-H3-Image's VAE (`p-h3-image_vae_*`) is accepted in place of `minimax_h3_image_vae_fp16`, with either text encoder. The two VAEs share the H3 encoder and latent statistics and differ only in the decoder, so the P-H3-Image VAE reads the checkpoint's latents as they are. On the same latent it draws fine texture more cleanly: frost, fur and foliage come out as distinct detail where MiniMax's VAE leaves jagged, pixel-level edges. Composition and colour do not change (the P-H3-Image VAE is about one level darker), and faces look almost the same. It is 3.1 GB in INT8 or 5.6 GB in bf16 against 1.2 GB, and it is marked as experimental like the text encoder.

![The same 16 MP latent decoded by MiniMax-H3-Image's VAE and by P-H3-Image's: the 2x crop of a frosted fur hat shows jagged pixels with the first and distinct flakes with the second](images/vae_compare.jpg)

Not used here: the `qwen3.5_9b_w4a8_gptq` prompt enhancer (the model expects a detailed English description of the whole picture, so write one or expand the prompt elsewhere), and the `nvfp4_awq` text encoder, which this extension still refuses because it encoded prompts wrongly in Forge Neo when last tried.

Its license is the MiniMax-H3-Image Community License, not MiniMax H3's: read it before commercial use.

### P-H3-Image

Files from [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy). Pick one file per part; precisions can be mixed.

| Part | Folder | bf16 | int8 (`int8_convrot`) | w4a8 |
| --- | --- | ---: | ---: | ---: |
| Checkpoint `p-h3-image_*` | `models/Stable-diffusion` | 40.5 GB | 21.2 GB | 13.4 GB |
| Text encoder `p-h3-image_text_encoder_*` | `models/text_encoder` | 9.1 GB | 5.1 GB | 3.6 GB |
| VAE `p-h3-image_vae_*` | `models/VAE` | 5.6 GB | 3.1 GB | (use int8) |

Pruna's own figures for ComfyUI: the bf16 set peaks at about 56 GB of VRAM at 8 MP, the int8 set at 31 GB, the w4a8 set with the int8 VAE at 21 GB. Forge Neo offloads what does not fit, at a cost in speed.

If you already have a MiniMax H3 FL2VA checkpoint, the 2 GB `loras/p-h3-image_lora_bf16.safetensors` applies P-H3-Image to it: select the H3 checkpoint, the P-H3-Image text encoder and VAE, and add `<lora:p-h3-image_lora_bf16:1>` to the prompt.

The **prompt upsampler** of Pruna's workflows (a Qwen3.5-9B text generator) is not part of this extension. P-H3-Image is sensitive to prompting: write full, specific prompts, or run the upsampler elsewhere and paste its output.

### MiniMax H3 itself

Up to 0.9.x an `h3` preset ran a MiniMax H3 video checkpoint with its own 32B text encoder and video VAE as a still-image model, for fine-tune LoRAs such as chroma-h3. It was never tested on a GPU, and MiniMax-H3-Image makes it redundant, so 0.10.0 removes it together with the video VAE. An H3 audio-video checkpoint still runs behind the P-H3-Image text encoder and VAE, as described above; with the 32B text encoder it is refused with a message that says what to select.

## Settings

Selecting a checkpoint applies the matching profile's sampler, schedule and CFG, and the UI presets carry the rest:

| | **MiniMax-H3-Image** preset | **P-H3-Image** preset |
| --- | --- | --- |
| Sampler, schedule | **H3-Image LCM**, Simple (MiniMax's grid) | Euler, **P-H3-Image** (Pruna's 8-step grid) |
| Steps, CFG | 6, 1 | 8, 1 |
| Shift | not used (slider hidden) | 1 |
| Size | 4 to 20 MP, best about 16 MP | about 8 MP: 2912×2912, 3360×2496, 3872×2176 |

### The H3-Image LCM sampler

Euler and Heun carry the model's own noise estimate from step to step. LCM instead takes the model's clean estimate at each step and adds fresh random noise for the next one. Below about 16 MP, MiniMax-H3-Image's last output heads turn the carried noise into speckle and grit, but handle fresh noise cleanly. So with LCM, MiniMax's own grid works at any size: Simple at 6 steps ends at sigma 0.232 and comes out clean.

**H3-Image LCM** is LCM with a noise scale that falls from 1.10 at the first step that adds noise to 0.90 at the last one, the setting of a community ComfyUI workflow (the final step goes to sigma 0 and adds none). Forge's own **LCM** keeps the scale at 1. Both draw their noise from the image's seeded generator, as Forge's other noise-adding samplers do.

The scale sets how much fine detail the picture gets: above 1 the model is handed more noise than the step's sigma says and keeps the extra as texture, and below 1 it smooths more. **Settings → MiniMax H3 → [H3] LCM noise, first step** and **[H3] LCM noise, last step** change the two ends, from 0.5 to 2.0; the steps between run linearly from one to the other, and the same value in both gives a flat scale, like ComfyUI's `s_noise`. The infotext records values other than 1.10 and 0.90, and pasting it sets them back.

Tested with Forge's own LCM on three prompts and four seeds at 3648×2432 (the noise ramp itself is not yet compared):

| | LCM, Simple | Euler or Heun, at this size |
| --- | --- | --- |
| 6 steps, ending at 0.232 (MiniMax's grid) | clean, natural skin, text as reliable as with Euler | speckle |
| 8 steps, ending at about 0.17 | clean, slightly more defined | gritty |
| P-H3-Image schedule, ending at 0.53 | smeared fabric and garbled text | clean with Heun, the smoothest |
| Model evaluations | 6 (8 at 8 steps) | Euler 8, Heun 15 at 8 steps |

With LCM the picture is the model's clean estimate from the last step, so the last sigma should be low: the opposite of the Euler rule in the table further down.

At 16 MP (4096×4096) Euler with Simple at 6 steps loses the speckle, with the same INT8 checkpoint and P-H3-Image text encoder: the model is tuned for that size. At 100% the same flaw shows in another form, as clumped, painterly texture: beards break into flat tufts and skin turns blotchy, like a photo from a small sensor with heavy noise reduction. At a distance, as in the skies and crowns below, it reads as crisp.

![Euler and H3-Image LCM, both Simple at 6 steps, on a baobab avenue at 4096x4096: both skies are clean, Euler's crowns are crisper](images/euler_16mp.jpg)

**Euler a** avoids the clumping. It adds fresh noise at each step too, about 70 to 85% of what the next output head sees on Simple at 6 steps, so its last steps get noise close to what the heads were trained on. At 16 MP it sits between the two: beards keep distinct strands, skin looks natural, and frost and fur have more bite than with LCM. On Simple and on H3-Image 6-step it gives almost the same picture (a mean difference of 2 of 255), so with Euler a the last sigma hardly matters.

![Euler, H3-Image LCM and Euler a at 16 MP, 2x crops of a frosted face and beard: Euler's beard is clumped and its skin blotchy, LCM's is smooth with soft strands, Euler a's keeps distinct strands and natural skin on both schedules](images/samplers_16mp.jpg)

![Heun on the P-H3-Image schedule, LCM on the P-H3-Image schedule, and LCM on Simple at 6 steps: crisp, smeared, then clean and natural](images/lcm_tram.jpg)

LCM pictures are softer and lower in contrast than Heun's. Heun is crisper, but it leaves small dark specks in bright areas, like dust on a scanned slide:

![Heun on H3-Image 8-step against LCM on Simple at 6 steps in a softly lit room: dark specks on the bright window with Heun, none with LCM](images/lcm_heun.jpg)

### Other samplers

Samplers that add fresh noise at each step also avoid most of Euler's speckle, each with its own look. Tested on the street scene with two seeds at 3648×2432, and on a portrait at 16 MP:

| Use | Sampler, schedule | Look |
| --- | --- | --- |
| Default | **H3-Image LCM**, Simple, 6 steps | natural, clean, the fastest |
| Crisper | **Euler a**, Simple, 6 steps | clean and natural with more bite: distinct hair strands, bold frost and fur |
| MiniMax's reference | **Euler**, Simple, 6 steps | speckle below about 9 MP; at 16 MP clumped, painterly texture at 100% |
| A little crisper, 8 steps | **Euler a**, H3-Image 8-step, 8 steps | clean and natural, crisper faces, text as reliable |
| Vivid | **ER SDE**, any schedule | saturated and the sharpest, but over-processed: haloed reflections, warped background faces, more text mistakes |
| Crisp | **Heun**, an H3-Image schedule | crisp, with dark dust specks in bright areas; 15 evaluations |

Euler a on Simple at 6 steps left faint pale blotches in a bright window on one picture of the room scene at 3648×2432; at 16 MP and on H3-Image 8-step none were seen. DPM++ SDE, DPM++ 2M SDE and DPM++ 3M SDE run (they gave NaN before 0.12.1) but are not compared here.

### The H3-Image schedules, for Euler and Heun

For Euler and Heun, MiniMax-H3-Image has three schedules of its own, each named for the step count it was tuned at. Each ends at sigma 0.42, above the range where those samplers fail:

| Schedule | Steps | What it is | Result |
| --- | ---: | --- | --- |
| **H3-Image 8-step** | 8 | a shifted flow curve from sigma 1 to 0.42, then 0 | the crispest |
| **H3-Image 8-step softer** | 8 | the same 0.42 end with a slower start: each sigma halfway between the 8-step curve and Pruna's grid | smoother skin and fewer dark specks, faces still defined |
| **H3-Image 6-step** | 6 | MiniMax's own six-point grid with its last point lifted from 0.232 to 0.42 | clean, three quarters of the time |

The first sigmas decide how smooth the picture is, and the last one barely matters. From crisp to smooth, the order is H3-Image 8-step, H3-Image 8-step softer, then the P-H3-Image schedule. The first sigmas also choose the composition: at 8.9 MP the three kept the same one on seed 42, as below, but at 6.4 MP they often gave different ones.

The same seed and prompt on the three schedules, with Heun at 3648×2432. Each row shows the whole picture and a 1:1 crop; open the image to see the crop at full size.

![H3-Image 8-step, H3-Image 8-step softer and P-H3-Image on a street scene: skin and fabric go from crisp to smooth](images/schedules_tram.jpg)

![The same three schedules on an indoor portrait of two people: hair, beard and skin go from crisp to smooth](images/schedules_couple.jpg)

**Heun** at 8 steps (15 model evaluations against Euler's 8) gives sharper faces than Euler on all three, with more small dark specks that look like dust on a scanned slide. Euler is twice as fast.

![Euler against Heun on H3-Image 8-step at 6.4 MP: the Heun face is sharper, the Euler face softer](images/heun_euler.jpg)

Each runs at any other step count too: the list is resampled between its two fixed ends, so 10 or 12 steps of the 8-step schedule sample the same curve more finely and never go below its last sigma. More steps are different, not better: 12 steps gave more skin texture and blemishes than 8. The step count also changes the composition, because the first sigmas choose it.

These schedules are a personal pick from same-seed tests on an RTX 5090 (Euler, CFG 1, 6.4 MP, the INT8 checkpoint with P-H3-Image's text encoder). At that size, with Euler, what decides the picture is the lowest sigma the model is evaluated at (at 16 MP, Simple at 6 steps is clean as well):

| Last sigma before 0 | Schedules that end there | Picture with Euler |
| --- | --- | --- |
| 0.76 and up | Krea 2 Reference, Flux2 (at this size) | under-denoised, down to a blur |
| 0.53 | P-H3-Image, MiniMax's grid without its last point (5 steps) | clean, smoother, a little more grain |
| 0.27 to 0.42 | the three H3-Image schedules, Linear Quadratic, Qwen Image 2.1 Turbo | clean and crisp, nearly the same picture across the range |
| 0.232 | Simple at 6 steps, which is **MiniMax's reference recipe** | speckle (clean with LCM, and with Euler at 16 MP) |
| below 0.2 | Simple, SGM Uniform, Beta, Bong Tangent and Normal at 8 steps | gritty: leathery skin, noise in flat areas (Simple at 8 steps is clean with LCM) |

Four rows of the table on one seed with Euler at 6.4 MP, with a 1:1 crop of the face below each picture:

![Krea 2 Reference, P-H3-Image, H3-Image 8-step and Simple at 8 steps on one portrait: waxy, smooth, crisp, then gritty skin](images/last_sigma.jpg)

MiniMax's reference recipe, Simple at 6 steps, against Simple at 8 steps and the P-H3-Image schedule, with Euler at 8.7 MP:

![Simple at 6 steps leaves speckle on the face and the wall, Simple at 8 steps leaves grit, P-H3-Image is clean](images/minimax_reference.jpg)

Every Forge schedule is mapped onto the sigma grid stored in the checkpoint, and Simple at 6 steps gives exactly the six sigmas its output heads were made for, so the reference recipe is one sampler away. The failure is not this port's: MiniMax's own ComfyUI workflow, run in SwarmUI, gives the same speckle, and MiniMax's diffusers scheduler takes an Euler step as well. It comes from Euler below 16 MP: LCM on the same sigmas is clean at any size, and so is Euler at 16 MP. The P-H3-Image schedule is Pruna's own sigma grid and ignores Shift; another step count resamples the same curve. Batch Size stays 1 (use Batch Count); Hires. fix and the Refiner are hidden while an H3 checkpoint is selected.

### Resolution shift (experimental)

MiniMax's six-point grid is a shifted flow curve: logit(σ) = ln 3 + 1.42·logit(t), within 0.02, so it is shift 3 with a steeper slope, used at every picture size. Krea 2, Flux and SD3 lower their shift for smaller pictures. **Settings → MiniMax H3 → [H3] Resolution shift** does the same for MiniMax-H3-Image: it multiplies the odds σ/(1 − σ) of each grid sigma by (tokens / tokens at 16 MP) ^ strength, where one token is 32×32 pixels. At 16 MP nothing changes. Below 16 MP every sigma drops, and above 16 MP every sigma rises. Strength 0.5 is SD3's rule, which halves the shift at 4 MP, and 0 (the default) keeps MiniMax's fixed grid. A negative strength (down to −1) turns the rule round: below 16 MP every sigma rises, and above 16 MP every sigma drops.

| Strength | Factor at 4 MP | Grid at 4 MP (2048×2048) |
| --- | ---: | --- |
| −0.5 | ×2.00 | 0.983, 0.940, 0.857, 0.695, 0.377 |
| −0.4 | ×1.74 | 0.981, 0.932, 0.839, 0.665, 0.345 |
| −0.25 | ×1.41 | 0.977, 0.918, 0.809, 0.617, 0.299 |
| 0 | ×1 | 0.968, 0.888, 0.750, 0.533, 0.232 |
| 0.25 | ×0.71 | 0.955, 0.848, 0.680, 0.446, 0.176 |
| 0.5 | ×0.50 | 0.937, 0.798, 0.600, 0.363, 0.131 |

Forge's schedules land on the moved grid as they land on the stock one, so Simple at 6 steps gives the six moved sigmas, and each output head still runs at its own step. The four H3 schedules move by the same factor. The infotext records the setting as "H3 Resolution shift".

**Result on the stock checkpoint: no gain, so leave it at 0.** I tested it on an RTX 5090 with the INT8 checkpoint, comparing same-seed pictures at strengths 0, 0.25 and 0.5 (and 1 once). At 9 MP (3008×3008), four seeds with H3-Image LCM and one scene each with Euler and Euler a changed by 3% or less in flat-area noise and fine texture. At 4 MP (2048×2048) the moved grid ends lower, and Euler and Euler a turn that into grit: noise in flat areas rose by 13 to 28% at 0.5, and strength 1 was worse still. With H3-Image LCM at 4 MP the result was mixed: slightly less flat-area noise and slightly more 2 to 8 px texture. The hatched fur and crunchy beards of the stock checkpoint at 4 MP stayed at every strength. At 4 MP the first steps change, so the composition moves as well.

**Negative strength: not tested yet.** The community [H3-Image Sigma Fix](https://github.com/Alex240z/H3-ImageSigmaFix) node for ComfyUI raises the grid by a fixed factor of 1.75 with each output head kept on its own step, which is the same move, and reports less crusty skin and fewer specks with Euler at 2048×2048. The positive-strength results above point the same way: a lower grid gave more grit at 4 MP. Euler is also clean at 16 MP on the stock grid, so a lift that shrinks to nothing at 16 MP fits better than a fixed one: −0.4 gives ×1.74 at 4 MP (the node's setting), ×1.48 at 6.4 MP, ×1.28 at 9 MP and ×1 at 16 MP. A higher grid also ends higher (0.345 at −0.4 and 4 MP), which suits Euler; with H3-Image LCM, whose picture is the clean estimate of the last step, a higher end may give a softer picture.

### Plain latent

MiniMax-H3-Image samples Forge's own image latent, 24 channels at 1/16 of the picture's size, as Forge's Krea 2 and Qwen-Image do. Forge's image tools then work on it:

- **Hires. fix** in txt2img, with latent and image upscalers. The second pass runs at the target size rounded down to a multiple of 16 and keeps the first pass's composition. Hires Checkpoint and Hires VAE / Text Encoder have to stay on "Use same". [H3] Output scale applies to the final picture only. The Hires. fix section shows for MiniMax-H3-Image only; after changing the setting below, select the checkpoint again or reload the page.
- **Inpainting** in img2img, every Masked content mode and Inpaint area, with [H3] Enable Reference off; with it on, a masked edit (see [Editing](#editing)).
- **Resize mode "Just resize (latent upscale)"** in standard img2img.
- **Variation seed** and **seed resize**. Seed resize keeps a composition only loosely with this model.
- **Batch Size above 1.** Each picture of a batch is the picture its seed gives alone (except inpainting, where Forge's mask blend draws unseeded noise for the whole batch). A batch needs one prompt: wildcards that give each picture its own prompt need Batch Count.

Versions before 0.27.0 handed Forge one packed latent with no image shape and refused those tools. The same seed gives the same picture either way, pixel for pixel (checked on an RTX 5090 with H3-Image LCM, Euler a, Heun, an edit and standard img2img, at 1 and 16 MP). **Settings → MiniMax H3 → [H3] Packed latent for MiniMax-H3-Image (fallback)** (off by default) brings the packed latent back, without the tools; the X/Y/Z plot axis "[H3] Packed latent" compares the two. P-H3-Image always samples the packed latent, because its audio stub rides in it.

### Output scale

The H3 VAEs decode each latent position into a 16×16 block of pixels, twice the side of most image models' VAEs, so much of the finest texture is invented by the decoder and can look gritty or "upscaled" at 100%. **Settings → MiniMax H3 → [H3] Output scale** shrinks each side of the decoded picture to **3/4**, **2/3**, **1/2** or **1/4** with an exact area filter before Forge saves it: each output pixel is the mean of the source area it covers. From a 16 MP picture (4096×4096), 3/4 gives 9.4 MP (3072×3072), 2/3 gives 7.5 MP (2731×2731) and 1/2 gives 4.2 MP (2048×2048). 1/2 is the cleanest and crispest per pixel; 3/4 and 2/3 also clear the decoder's cross-hatched texture and keep more pixels, a little softer per pixel. A side that does not divide is rounded to the nearest pixel, which shifts the aspect ratio by less than 0.05%. The infotext records the setting; its Size stays the generated size. The setting averages away the decoder's pixel-level texture but not the sampler's speckle or clumping, which are larger than a pixel: for those, use H3-Image LCM or Euler a.

### Blank reference (experimental)

A tip from ComfyUI users: give MiniMax-H3-Image an empty picture as if for an edit. **Blank reference** in the MiniMax H3 panel does that in txt2img. A black 1024×1024 picture becomes `<Picture 1>`, without editing anything. The prompt stays as it is. The picture reaches the model in two places: as a vision block before the prompt in the text encoder, and as reference rows (its latent, never denoised) in the DiT's sequence.

In seven same-seed pairs at 16 MP (RTX 5090, INT8 checkpoint), the pictures with the blank reference had more saturation (six of seven, 8 to 23%), deeper shadows and less pixel-level grit. On the herder portrait, the 1-pixel texture halved. They also had a different composition every time, as a different seed would. The one 4 MP pair went the other way. The black picture also wants slightly different H3-Image LCM noise settings: of the tested settings, a first-step noise of 1.2 and a last-step noise of 0.9 gave the least grit.

**Blank reference from** and **to** limit it to part of the denoising, in percent, as ControlNet's start and end do. Each value becomes a noise level of the model's own schedule, so the range means the same thing at any step count and with any schedule. On MiniMax-H3-Image's six-step grid, each sixth is one step: 33 starts at the third step, 50 at the fourth. The first steps decide the composition and the last ones the texture. So "from 33" or "from 50" keeps the composition of the plain prompt and lets the blank reference shape the rest. For part of the denoising, the text encoder runs twice, once with the picture and once without, and each step takes the prompt that matches. The steps without the reference run on a shorter sequence. The range 0-100 is every step; the sliders start at 33-100.

The infotext records the range as "H3 Blank reference" (or "off" for a MiniMax-H3-Image picture made without it), and pasting it sets the panel back. A pasted infotext without the entry, from an older picture or another model, leaves the panel as it is, so a box ticked by default in `ui-config.json` stays ticked. The option is for MiniMax-H3-Image only. P-H3-Image sizes an edit's pictures at the generated size, so a blank one would double every step. An img2img edit keeps its own pictures and ignores the option.

**Suggested range, and the default: from 33 to 100.** In same-seed tests at 16 MP with LCM noise 1.2 / 0.9, "from 33" and "from 50" kept the composition of the picture without the reference: a herder portrait, a tram scene and a room interior. They also had less pixel-level grit: about 12% less with "from 33", and 8% less with "from 50" on the portrait. The full reference removed about twice as much, but it changed the composition every time. "From 33" also gave slightly more colour (2 to 6% more saturation). The darker, more saturated look of the full reference mostly did not come through, because the first steps set the overall tone. The full reference can also fix the structure of a picture: in one room scene, only the full reference gave a correct reflection in a mirror. A range that starts later keeps the structure of the picture without the reference.

### Live preview

**Settings → Live Previews → Live Preview Method** works as for any other model. **RGB** (Forge's default) shows a small, blurry picture, one pixel per 16×16 block. **TAESD** shows the picture at full detail with madebyollin's [taeh3](https://github.com/madebyollin/taehv), a tiny decoder made for H3's latents. ComfyUI uses the same decoder for its MiniMax-H3-Image previews, and the extension shows the same frame. Previews larger than 2048 pixels on the long side are shrunk to 2048, because Forge converts and sends each preview to the browser. The first preview with TAESD downloads `taeh3.safetensors` (22.7 MB) into Forge's `models/VAE-taesd` folder. If the download fails, the console says so once and the RGB preview stays. Only the preview uses taeh3: **Settings → VAE → VAE for Decoding** set to TAESD still saves the picture from the full H3 VAE. Kijai's earlier `taeh3.safetensors` from Kijai/MiniMax-H3-TAE is a different decoder: if that file is in `models/VAE-taesd`, the console says so, and deleting it lets the preview download madebyollin's. The TAESD preview has not been checked on a GPU yet.

## Editing

**Settings → MiniMax H3 → [H3] Enable Reference** (on by default, like Forge's Klein and Krea 2 settings) decides what img2img does. On, it is an edit, with MiniMax-H3-Image or P-H3-Image:

- the input image is `<Picture 1>`, the picture to edit;
- turn on **ImageStitch Integrated** and add the references to its gallery: `<Picture 2>`, `<Picture 3>` and so on, 16 pictures in all for MiniMax-H3-Image, 8 for P-H3-Image;
- write the instruction and name the pictures ("put the hat from <Picture 2> on the person in <Picture 1>");
- Width and Height set the output. Resize mode and Denoising strength are not used: the model generates the whole picture from noise, conditioned on the pictures.
- with MiniMax-H3-Image, an inpainting mask makes it a **masked edit**: the model still generates the whole picture, and Forge keeps the input image outside the mask at every step and pastes it back at the end. Use Inpaint area **Whole picture**; "Only masked" is refused, since it would generate a crop while `<Picture 1>` is the whole picture. On an RTX 5090 the mask edge left no seam, even across an object.

The two models take the pictures their own way, as their ComfyUI nodes do:

| | MiniMax-H3-Image | P-H3-Image |
| --- | --- | --- |
| Picture for the VAE | short edge brought into 1024 to 2048 | within the output area, never enlarged |
| Picture for the text encoder | short edge 1024 | within 1 MP |
| Prompt | used as written | a short instruction gets `Edit <Picture 1>. ` in front; one that already starts that way, or an edit brief from Pruna's upsampler, is used as it is |
| Good output size | 4 MP and up | about 4 MP (2048×2048, 2368×1760, 2720×1536) |

Every reference adds its own tokens to the sequence: sixteen large pictures are a much longer run than one.

With the stand-alone **[Snapback](https://github.com/aoleg/sd-forge-neo-Snapback)** extension installed, an edit gets the pixels it did not change put back from `<Picture 1>` after the edit, so a chain of edits does not drift. It applies when `<Picture 1>` has the proportions of the output (within 2 %); with other proportions the model lays the picture out anew and the result is left as generated. The extension tells Snapback the size the VAE saw `<Picture 1>` at, which for MiniMax-H3-Image is often half the side of a 16 MP output, so that Snapback does not count detail the model never saw as a change. An H3 edit does not keep the picture's exact grid: measured on MiniMax-H3-Image, it comes back zoomed by 0.5 to 0.8 % about the centre, even when told to keep everything, so the extension asks Snapback to line the two pictures up before comparing them. Lined up, Snapback treated 6 to 26 % of the picture as changed instead of 29 to 51 %.

Off, img2img is Forge's own with either model: the input image is encoded, noised at Denoising strength and denoised on the profile's schedule; with MiniMax-H3-Image, inpainting works too. With MiniMax-H3-Image the schedules stop at sigma 0.42 or above, so even a low Denoising strength starts from a heavily noised picture: gentle refinement is not what this mode does.

## Known unknowns

- MiniMax-H3-Image with P-H3-Image's text encoder is an experiment: one same-seed comparison gave a similar composition with different small details, and all the schedule tests above used it.
- MiniMax-H3-Image with Molmo2-8B has been checked as far as the conditioning: both files load and encode on an RTX 5090, and the numbers above compare it with the 32B encoder. No picture has been generated with it yet.
- MiniMax-H3-Image runs at up to 16 MP, with either text encoder and either image VAE. Its reference recipe (Euler, Simple, 6 steps) is clean at 16 MP and leaves speckle below about 9 MP, in ComfyUI too; the H3-Image LCM sampler avoids it at any size. It has not been tried for edits.
- The working-memory reservation (192 KiB per token plus 1 GiB) comes from one measured run, MiniMax-H3-Image with the INT8 DiT on a 32 GB card, which used about 150 KiB per token. Edits with reference pictures and P-H3-Image have not been measured. The console prints the measured figure on the first step of every generation.
- The stock MiniMax H3 checkpoint with Pruna's LoRA has not been run yet.
- P-H3-Image's text-to-image is soft in small detail at every size tried. The sampling path matches ComfyUI's stage by stage, and the launch flags that lower precision made no difference, so the comparison left is the same prompt in ComfyUI.

## Credits

- **[minimax-h3-forge-neo](https://github.com/eduardoabreu81/minimax-h3-forge-neo)** by Eduardo Abreu, the video extension this fork starts from
- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)** and **[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)** by MiniMax
- **[Pruna AI](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)**: P-H3-Image
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)**: reference implementation of the models
- **[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)**: the MiniMax-H3-Image and H3 model files
- **[Kijai](https://huggingface.co/Kijai)**: the W4A8 checkpoints
- **[madebyollin](https://github.com/madebyollin/taehv)**: taeh3, the TAESD live preview decoder (MIT)
- **[Merserk](https://huggingface.co/Merserk/MiniMax-H3-INT4-ConvRot)**: the INT4 text encoder
- **[Molmo2](https://huggingface.co/allenai/Molmo2-8B)** by the Allen Institute for AI; **[Alisson Anjos](https://github.com/alisson-anjos/ComfyUI-Molmo2-H3)**: its INT8 ConvRot package, the H3 projection and the ComfyUI node this port follows (Apache 2.0); **[Kalponic Studio](https://huggingface.co/KalponicStudio/Molmo2-8B-H3Encoder-Ojon)**: the cut-down copy; **[ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj)** by nicolab28: the projection format (MIT)
- **[unsloth](https://huggingface.co/unsloth/MiniMax-H3-GGUF)**: GGUF checkpoints

## License

AGPL-3.0, see [LICENSE](LICENSE). The model weights have their own terms: MiniMax-H3-Image is under the MiniMax-H3-Image Community License (separate authorization above a revenue threshold or for hosted services); P-H3-Image and MiniMax H3 are under the MiniMax H3 Community License, which excludes some regions and requires "Powered by MiniMax H3" on products built with them; the Qwen3-VL parts of P-H3-Image's text encoder are Apache 2.0, and so is Molmo2.

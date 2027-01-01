"""Trusted graphs with server-owned file bindings and a typed prompt."""

import json

from . import latents


def graph(engine, run):
    snap = run.request
    paths = latents.check(engine, snap)
    qwen = snap.recipe == latents.QWEN
    family = "qwen_image_2_1" if qwen else "sdxl"
    opts = f'backend = "vulkan0", family = "{family}", params_backend = "disk"'
    convert = "dit_to_vae_latents" if qwen else "unet_to_vae_latents"
    if snap.decode_from:
        file = latents.verify(engine, snap, snap.decode_from)
        inputs = {"cache_path": file, "vae_path": paths["full"]}
        conv = ", conv_scale = 0.03125" if snap.recipe == latents.V17 else ""
        body = f"""
    vae = load_vae(vae_path, {opts}{conv})
    latent = tensor::load(cache_path)
"""
    else:
        _, _, temp = latents.paths_for(engine.data_dir, run.job_id)
        temp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        model = paths.get("diffusion_model", paths.get("model"))
        inputs = {
            "cache_path": temp,
            "vae_path": paths["tae"],
            "model_path": model,
            "adapter_path": paths["adapter"],
            "prompt": snap.prompt,
        }
        if qwen:
            inputs.update(text_path=paths["llm"], vision=paths["llm_vision"])
            text = "load_text_encoder(text_path, vision_path = vision, " + opts + ")"
        elif snap.recipe == latents.V8:
            inputs.update(clip_l=paths["clip_l"], clip_g=paths["clip_g"])
            text = (
                "load_text_encoder(clip_l, clip_l_path = clip_l, clip_g_path = clip_g, "
                + opts
                + ")"
            )
        else:
            text = "load_text_encoder(model_path, " + opts + ")"
        loader = "load_dit" if qwen else "load_unet"
        spec = latents.SPECS[snap.recipe]
        width = snap.size[0]
        body = f"""
    base_model = {loader}(model_path, {opts})
    text = {text}
    vae = load_tae(vae_path, {opts})
    adapter = load_lora(adapter_path)
    model = apply_lora(base_model, adapter, weight = 1.0, mode = "auto")
    base = tensor::zeros(latent_shape(vae, width = {width}, height = {width}))
    positive = encode_prompt(text, prompt, width = {width}, height = {width}, clip_skip = -1)
    pos = predictor(model, positive, guidance = 3.5, prediction = "auto")
    guided = cfg(pos, pos, scale = 1.0)
    sigmas = make_sigmas(guided, latent = base, steps = 4, scheduler = "{spec["scheduler"]}")
    rng = make_rng("cuda", seed = {snap.seed})
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = "{spec["sampler"]}", rng = rng, eta = 0.0)
    tensor::save(cache_path, latent)
"""
    # The loader requires literal resources. Only internal allow-listed paths
    # become bindings. The prompt always travels out of band as a typed input.
    bindings = "\n".join(
        f"    {k} = {json.dumps(str(v), ensure_ascii=False)}"
        for k, v in inputs.items()
        if k != "prompt"
    )
    inputs = {k: v for k, v in inputs.items() if k == "prompt"}
    source = f"""var {{
{bindings}
}}
fn main({", ".join(inputs)}) {{{body}
    image = vae_decode(vae, {convert}(vae, latent), tiling = tiling(enabled = true))
    return image::encode(image, format = "png")
}}"""
    return {
        "source": source,
        "inputs": {k: {"type": "string", "value": str(v)} for k, v in inputs.items()},
    }

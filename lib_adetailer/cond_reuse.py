"""
Encode each prompt only once per generation.

Every region runs its own img2img, and the cond cache of the WebUI never hits there, as its key
includes the hash of the init latent and the resolution. On top of the encoding itself, this also
swaps the text encoder and the diffusion model in and out of VRAM for every single region.
"""

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import torch

from backend.args import dynamic_args
from modules import errors, sd_models, shared
from modules.processing import StableDiffusionProcessingImg2Img
from modules.prompt_parser import (
    ComposableScheduledPromptConditioning,
    MulticondLearnedConditioning,
    ScheduledPromptConditioning,
)
from modules.shared import opts

MAX_ENTRIES = 32

# Engines whose text encoding does not depend on the input image
SIZE_IN_VECTOR = ("StableDiffusionXL", "Mugen")
TEXT_ONLY = (*SIZE_IN_VECTOR, "StableDiffusion", "Chroma", "Lumina2", "ZImage", "Flux")


def _supported(model) -> bool:
    name = type(model).__name__
    return name in TEXT_ONLY and not (name == "Flux" and dynamic_args.kontext)


def _networks(data: dict) -> tuple:
    return tuple(
        (name, tuple(tuple(str(x) for x in params.items) for params in data[name]))
        for name in sorted(data or {})
    )


def _key(p, model, prompt, negative, steps, hires_steps, networks) -> tuple:
    return (
        prompt,
        negative,
        steps,
        hires_steps,
        _networks(networks),
        p.distilled_cfg_scale if type(model).__name__ == "Flux" else None,
        str(sd_models.model_data.forge_loading_parameters),
        id(model),
        getattr(opts, "sd_lora", None),
        getattr(opts, "extra_networks_default_multiplier", None),
        opts.CLIP_stop_at_last_layers,
        opts.sdxl_crop_left,
        opts.sdxl_crop_top,
        getattr(opts, "sdxl_zero_neg", None),
        opts.emphasis,
    )


def _resize_schedules(model, schedules: list, w: int, h: int) -> list:
    """SDXL appends (height, width, crop_h, crop_w, target_h, target_w) to the pooled output"""
    height = model.embedder(torch.Tensor([h]))
    width = model.embedder(torch.Tensor([w]))
    dim = height.shape[-1]

    res = []
    for end_at_step, cond in schedules:
        vector = cond["vector"].clone()
        size = torch.cat([height, width]).flatten().to(vector)
        vector[-6 * dim : -4 * dim] = size
        vector[-2 * dim :] = size
        res.append(ScheduledPromptConditioning(end_at_step, {**cond, "vector": vector}))
    return res


class CondStore:
    def __init__(self):
        self.entries: OrderedDict[tuple, tuple[int, int, Any]] = OrderedDict()

    def put(self, key: tuple, w: int, h: int, cond):
        self.entries[key] = (w, h, cond)
        self.entries.move_to_end(key)
        while len(self.entries) > MAX_ENTRIES:
            self.entries.popitem(last=False)

    def get(self, key: tuple, model, w: int, h: int):
        if (entry := self.entries.get(key)) is None:
            return None

        _w, _h, cond = entry
        if (_w, _h) == (w, h) or type(model).__name__ not in SIZE_IN_VECTOR:
            return cond

        if isinstance(cond, list):  # negative
            return _resize_schedules(model, cond, w, h)

        return MulticondLearnedConditioning(
            shape=(1,),
            batch=[
                [
                    ComposableScheduledPromptConditioning(
                        _resize_schedules(model, c.schedules, w, h), c.weight
                    )
                    for c in cond.batch[0]
                ]
            ],
        )

    def absorb(self, p: "StableDiffusionProcessing"):
        """Take over what the main generation has already encoded"""
        model = shared.sd_model
        if not _supported(model):
            return

        for negative, (params, conds, *_) in ((False, p.cached_c), (True, p.cached_uc)):
            if params is None:
                continue
            try:
                prompts, steps, hires_steps, networks, *_ = params
                # any difference in settings since then -> do not reuse
                if p.cached_params(prompts, steps, networks, hires_steps) != params:
                    continue
                for i, prompt in enumerate(prompts):
                    key = _key(p, model, prompt, negative, steps, hires_steps, networks)
                    if negative:
                        cond = conds[i]
                    else:
                        cond = MulticondLearnedConditioning((1,), [conds.batch[i]])
                    self.put(key, p.width, p.height, cond)
            except Exception as e:
                errors.display(e, "cond reuse")


class ADetailerImg2Img(StableDiffusionProcessingImg2Img):
    cond_store: CondStore = None

    def get_conds_with_caching(
        self,
        function,
        required_prompts,
        steps,
        caches,
        extra_network_data,
        hires_steps=None,
    ):
        def encode():
            return super(ADetailerImg2Img, self).get_conds_with_caching(
                function,
                required_prompts,
                steps,
                caches,
                extra_network_data,
                hires_steps,
            )

        model = shared.sd_model
        if (
            self.cond_store is None
            or len(required_prompts) != 1
            or not _supported(model)
        ):
            return encode()

        negative = bool(required_prompts.is_negative_prompt)
        key = _key(
            self,
            model,
            required_prompts[0],
            negative,
            steps,
            hires_steps,
            extra_network_data,
        )

        if (
            hit := self.cond_store.get(key, model, self.width, self.height)
        ) is not None:
            return [hit] if negative else hit

        res = encode()
        self.cond_store.put(key, self.width, self.height, res[0] if negative else res)
        return res

# -*- coding: utf-8 -*-
"""FasterLivePortrait 适配层：按官方真实 API 加载本地模型，不经过任何网络服务。"""
from __future__ import annotations

import os
import sys
from pathlib import Path


class PortraitAdapter:
    def __init__(self, cfg: dict, root: Path, vendor: Path, backend: str,
                 source_path: Path, template_path: Path | None = None,
                 rebuild_assets: bool = False):
        self.cfg, self.root, self.vendor = cfg, root, vendor
        self.backend = backend
        cfg_name = cfg["paths"]["trt_cfg"] if backend == "trt" else cfg["paths"]["onnx_cfg"]
        cfg_path = vendor / cfg_name
        if not cfg_path.exists():
            raise RuntimeError(
                f"找不到推理配置 {cfg_path}。请先运行安装脚本（00_install.bat / .sh）。"
            )
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        # vendor 内部模型路径与 mask_crop_path 都是相对路径，必须切到 vendor 根
        self._cwd = os.getcwd()
        os.chdir(vendor)

        from omegaconf import OmegaConf
        from src.pipelines.faster_live_portrait_pipeline import FasterLivePortraitPipeline

        infer = OmegaConf.load(cfg_name)
        self.infer_cfg = infer
        self.pipe = FasterLivePortraitPipeline(cfg=infer, is_animal=False)

        p = dict(cfg.get("portrait", {}))
        crop_override = p.pop("crop", {})
        self.pipe.update_cfg(p)
        self.pipe.update_cfg(crop_override)
        print(f"[studio] backend={backend}, flag_stitching={infer.infer_params.flag_stitching}, "
              f"flag_pasteback={infer.infer_params.flag_pasteback}, "
              f"src_scale={infer.crop_params.src_scale}", flush=True)

        if not source_path.exists():
            raise RuntimeError(
                f"源图不存在: {source_path}\n"
                f"请把一张正面、中性表情、光线均匀的人像放到该路径（建议 1024x1024）。"
            )
        loaded = False
        if template_path and template_path.exists() and not rebuild_assets:
            try:
                import torch
                try:
                    data = torch.load(str(template_path), map_location="cpu", weights_only=False)
                except TypeError:
                    data = torch.load(str(template_path), map_location="cpu")
                if str(data.get("source_path", "")) == str(source_path) and data.get("src_infos"):
                    dev = self.pipe.device

                    def to_dev(x):
                        if hasattr(x, "to"):
                            return x.to(dev)
                        if isinstance(x, list):
                            return [to_dev(v) for v in x]
                        return x

                    self.pipe.src_imgs = data["src_imgs"]
                    self.pipe.src_infos = [to_dev(info) for info in data["src_infos"]]
                    self.pipe.source_path = str(source_path)
                    loaded = True
                    print(f"[studio] 已加载预烘焙资产 {template_path.name}（跳过源图检测与外观编码）", flush=True)
                else:
                    print("[studio] 模板与当前源图不匹配，回退到在线 prepare_source", flush=True)
            except Exception as e:
                print(f"[studio] 模板加载失败({e})，回退到在线 prepare_source", flush=True)
        if not loaded:
            ok = self.pipe.prepare_source(str(source_path), realtime=True)
            if not ok:
                raise RuntimeError(f"源图未检测到人脸: {source_path}")
            print("[studio] 在线 prepare_source 完成；建议运行 tools/build_assets.py 烘焙成模板", flush=True)
        self.frame_id = 0

    def run(self, frame_bgr):
        """返回 512x512 RGB 生成脸；无人脸时返回 None。"""
        try:
            img_crop, out_crop, _pstbk, _motion = self.pipe.run(
                frame_bgr,
                self.pipe.src_imgs[0],
                self.pipe.src_infos[0],
                first_frame=(self.frame_id == 0),
            )
        except Exception as e:
            print(f"[studio] pipeline 异常: {e}", flush=True)
            return None
        self.frame_id += 1
        return out_crop

    def restore_cwd(self):
        os.chdir(self._cwd)

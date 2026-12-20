"""Pose-only early stopping across a real tiny CPU training interruption."""
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

from test_prepare_dataset import TinyExperiment


class PoseStoppingTest(TinyExperiment):
    def test_main_resume(self):
        config = self.exp / 'config/dataset.yaml'
        options = yaml.safe_load(config.read_text())
        options['stages']['main'].update(train=2, val=1)
        options['main_early_stopping'] = dict(min_epochs=3, patience=2)
        config.write_text(yaml.safe_dump(options))
        self.run_cli('--stage', 'main', '-j', '1')
        (self.exp / 'weights').mkdir()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', YOLO_OFFLINE='true',
                   YOLO_CONFIG_DIR=str(self.exp / 'settings'), YOLO_AUTOINSTALL='false',
                   OMP_NUM_THREADS='2')
        # Box fitness keeps improving. Pose ties for all 3 epochs.
        code = """
import sys, torch
sys.path.insert(0, 'scripts')
from ultralytics import YOLO
import train, training_logs as tl
from training_logs import LoggedPoseTrainer as Trainer
if '--resume' not in sys.argv:
    torch.save({'model': YOLO('yolo26n-pose.yaml').model}, 'weights/yolo26n-pose.pt')
validate = Trainer.validate
log = Trainer.log_epoch
def fixed_validation(self):
    scores, fitness = validate(self)
    scores[tl.POSE_METRIC] = 0.5
    return scores, 0.5 + 0.01 * self.epoch
def interrupt_after_save(self):
    log(self)
    if self.epoch == 1:
        raise KeyboardInterrupt
Trainer.validate = fixed_validation
Trainer.log_epoch = interrupt_after_save
try:
    train.main()
except KeyboardInterrupt:
    assert '--resume' not in sys.argv
"""
        out = self.exp / 'results/main_rgb_seed0_wsl_b64'
        weights = self.exp / 'weights/main_rgb_seed0_wsl_b64'
        for resume in (False, True):
            args = [sys.executable, '-B', '-c', code, '--stage', 'main', '--format', 'rgb']
            if resume:
                args.append('--resume')
            r = subprocess.run(args, cwd=self.exp, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(r.returncode, 0, r.stdout[-900:] + r.stderr[-1600:])
            info = json.loads((out / 'run_info.json').read_text())
            self.assertEqual(info['best_pose']['epoch'], 1)
            if not resume:
                best = (weights / 'best_pose.pt').read_bytes()
                self.assertEqual(info['attempts'][-1]['status'], 'interrupted')
        self.assertEqual(info['attempts'][-1]['status'], 'completed')
        self.assertEqual(info['attempts'][-1]['last_epoch'], 3)
        self.assertEqual(info['attempts'][-1]['stop_reason'], 'pose_patience')
        self.assertEqual((weights / 'best_pose.pt').read_bytes(), best)
        self.assertTrue((weights / 'checkpoints/epoch_003.pt').exists())
        r = subprocess.run([sys.executable, '-B', '-c',
            "import sys; sys.path.insert(0,'scripts'); from train_all import action; assert action('rgb',0)=='skip'"],
            cwd=self.exp, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

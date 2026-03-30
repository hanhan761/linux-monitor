#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作站算力监控脚本
==================
功能：
  1. 检测超出 GPU 显存配额的进程及其 conda 环境
  2. 检测超出 CPU 核心配额的进程及其 conda 环境
  3. 检查存储文件夹中每个用户子文件夹的大小是否超出配额
  4. 每 30 分钟记录心跳
  5. 每天 21:00 导出 CSV 日报（全中文）

依赖：psutil (pip install psutil)
系统：Linux / Ubuntu，需安装 NVIDIA 驱动（nvidia-smi）
"""

import json
import csv
import os
import sys
import subprocess
import time
import logging
import psutil
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

# ============================================================
# 日志配置
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR = SCRIPT_DIR / "logs"
REPORT_DIR = LOG_DIR / "reports"
LOG_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "monitor.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("workstation_monitor")


# ============================================================
# 配置读取
# ============================================================
def load_config(config_path: str = None) -> dict:
    """读取 JSON 配置文件"""
    if config_path is None:
        config_path = SCRIPT_DIR / "config.json"
    config_path = Path(config_path)
    if not config_path.exists():
        logger.error(f"配置文件不存在: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    # 校验必要字段
    required_fields = [
        "gpu_memory_limit_mb",
        "cpu_limit_cores",
        "storage_path",
        "storage_limit_gb",
    ]
    for field in required_fields:
        if field not in config:
            logger.error(f"配置文件缺少必要字段: {field}")
            sys.exit(1)
    # 默认值
    config.setdefault("check_interval_seconds", 60)
    config.setdefault("heartbeat_interval_minutes", 30)
    config.setdefault("report_time", "21:00")
    return config


# ============================================================
# Conda 环境检测
# ============================================================
def get_conda_env(pid: int) -> str:
    """
    通过 /proc/<pid>/environ 和 /proc/<pid>/cmdline 检测 conda 环境名称。
    返回环境名，无法检测时返回 "未知"。
    """
    # 方法 1: 通过环境变量 CONDA_DEFAULT_ENV
    try:
        environ_path = f"/proc/{pid}/environ"
        with open(environ_path, "r") as f:
            env_str = f.read()
        for item in env_str.split("\0"):
            if item.startswith("CONDA_DEFAULT_ENV="):
                return item.split("=", 1)[1]
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass

    # 方法 2: 通过 cmdline 中的 python 路径推断
    try:
        cmdline_path = f"/proc/{pid}/cmdline"
        with open(cmdline_path, "r") as f:
            cmdline = f.read()
        parts = cmdline.split("\0")
        for part in parts:
            # 查找类似 /home/user/miniconda3/envs/myenv/bin/python 的路径
            if "envs" in part and ("python" in part or "conda" in part):
                # 提取 envs/ 后面的环境名
                idx = part.find("envs/")
                if idx != -1:
                    remaining = part[idx + 5:]
                    env_name = remaining.split("/")[0]
                    if env_name:
                        return env_name
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass

    return "未知"


def get_process_user(pid: int) -> str:
    """获取进程的所属用户名"""
    try:
        proc = psutil.Process(pid)
        return proc.username()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "未知"


def get_process_name(pid: int) -> str:
    """获取进程名称"""
    try:
        proc = psutil.Process(pid)
        return proc.name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "未知"


# ============================================================
# GPU 显存监控
# ============================================================
def check_gpu_memory(limit_mb: int) -> list:
    """
    检测超出 GPU 显存配额的进程。
    返回超出配额的进程列表，每项包含：
      {"时间戳", "类型", "用户", "PID", "进程名", "conda环境", "使用量", "配额"}
    """
    violations = []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            logger.warning(f"nvidia-smi 调用失败: {result.stderr.strip()}")
            return violations

        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
                used_mb = int(parts[1])
            except ValueError:
                continue

            if used_mb > limit_mb:
                user = get_process_user(pid)
                conda_env = get_conda_env(pid)
                proc_name = get_process_name(pid)
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                violations.append(
                    {
                        "时间戳": now_str,
                        "类型": "GPU显存",
                        "用户": user,
                        "PID": str(pid),
                        "进程名": proc_name,
                        "conda环境": conda_env,
                        "使用量": f"{used_mb}MB",
                        "配额": f"{limit_mb}MB",
                    }
                )
                logger.warning(
                    f"[GPU超额] 用户={user} PID={pid} 进程={proc_name} "
                    f"conda={conda_env} 使用={used_mb}MB 配额={limit_mb}MB"
                )
    except FileNotFoundError:
        logger.error("nvidia-smi 未找到，请确认已安装 NVIDIA 驱动")
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi 调用超时")
    return violations


# ============================================================
# CPU 监控（按核心数）
# ============================================================
def check_cpu_usage(limit_cores: int) -> list:
    """
    检测超出 CPU 核心配额的进程。
    CPU 使用量按核心数衡量：psutil 的 cpu_percent / 100 = 核心数。
    返回超出配额的进程列表。
    """
    violations = []
    limit_percent = limit_cores * 100  # 转为百分比阈值

    for proc in psutil.process_iter(["pid", "name", "username", "cpu_percent"]):
        try:
            info = proc.info
            cpu_pct = info.get("cpu_percent", 0)
            if cpu_pct is None:
                continue
            if cpu_pct > limit_percent:
                pid = info["pid"]
                conda_env = get_conda_env(pid)
                used_cores = round(cpu_pct / 100, 2)
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                violations.append(
                    {
                        "时间戳": now_str,
                        "类型": "CPU",
                        "用户": info.get("username", "未知"),
                        "PID": str(pid),
                        "进程名": info.get("name", "未知"),
                        "conda环境": conda_env,
                        "使用量": f"{used_cores}核",
                        "配额": f"{limit_cores}核",
                    }
                )
                logger.warning(
                    f"[CPU超额] 用户={info.get('username')} PID={pid} "
                    f"进程={info.get('name')} conda={conda_env} "
                    f"使用={used_cores}核 配额={limit_cores}核"
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return violations


# ============================================================
# 存储文件夹检查
# ============================================================
def check_storage(storage_path: str, limit_gb: float) -> list:
    """
    检查存储总文件夹下每个用户子文件夹的大小。
    返回所有用户文件夹的使用情况列表：
      {"用户文件夹", "大小_GB", "配额_GB", "是否超额"}
    """
    results = []
    storage = Path(storage_path)
    if not storage.exists():
        logger.error(f"存储路径不存在: {storage_path}")
        return results

    for entry in sorted(storage.iterdir()):
        if not entry.is_dir():
            continue
        folder_name = entry.name
        # 使用 du 获取文件夹大小（字节）
        try:
            result = subprocess.run(
                ["du", "-sb", str(entry)],
                capture_output=True,
                text=True,
                timeout=300,  # 大文件夹可能耗时较长
            )
            if result.returncode == 0:
                size_bytes = int(result.stdout.strip().split()[0])
                size_gb = round(size_bytes / (1024**3), 2)
            else:
                logger.warning(f"du 命令失败: {folder_name} - {result.stderr.strip()}")
                size_gb = -1
        except (subprocess.TimeoutExpired, ValueError) as e:
            logger.warning(f"检查文件夹大小失败: {folder_name} - {e}")
            size_gb = -1

        exceeded = "是" if size_gb > limit_gb else "否"
        if size_gb > limit_gb:
            logger.warning(
                f"[存储超额] 文件夹={folder_name} "
                f"使用={size_gb}GB 配额={limit_gb}GB"
            )
        results.append(
            {
                "用户文件夹": folder_name,
                "大小_GB": str(size_gb),
                "配额_GB": str(limit_gb),
                "是否超额": exceeded,
            }
        )
    return results


# ============================================================
# 心跳记录
# ============================================================
class HeartbeatManager:
    """管理心跳记录，存储在内存中，用于写入每日 CSV"""

    def __init__(self):
        self.records = []  # 当天所有心跳记录

    def record(self):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.records.append({"时间戳": now_str, "状态": "正常"})
        logger.info(f"[心跳] 脚本运行正常 - {now_str}")

    def get_today_records(self):
        """获取今天的心跳记录"""
        today_str = datetime.now().strftime("%Y-%m-%d")
        return [r for r in self.records if r["时间戳"].startswith(today_str)]

    def clear_old_records(self):
        """清理非今天的心跳记录"""
        today_str = datetime.now().strftime("%Y-%m-%d")
        self.records = [r for r in self.records if r["时间戳"].startswith(today_str)]


# ============================================================
# CSV 日报导出
# ============================================================
def export_daily_report(
    heartbeat_records: list,
    storage_records: list,
    violation_records: list,
):
    """
    导出每日 CSV 报告，包含：
      1. 心跳记录
      2. 存储占用情况
      3. 超出配额的进程记录
    所有内容使用中文。
    """
    today_str = datetime.now().strftime("%Y-%m-%d")
    report_path = REPORT_DIR / f"日报_{today_str}.csv"

    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        # Section 1: 心跳记录
        writer.writerow(["# 一、脚本心跳记录"])
        writer.writerow(["时间戳", "状态"])
        if heartbeat_records:
            for rec in heartbeat_records:
                writer.writerow([rec["时间戳"], rec["状态"]])
        else:
            writer.writerow(["今日无心跳记录", ""])
        writer.writerow([])  # 空行分隔

        # Section 2: 存储占用情况
        writer.writerow(["# 二、存储占用情况"])
        writer.writerow(["用户文件夹", "大小(GB)", "配额(GB)", "是否超额"])
        if storage_records:
            for rec in storage_records:
                writer.writerow(
                    [rec["用户文件夹"], rec["大小_GB"], rec["配额_GB"], rec["是否超额"]]
                )
        else:
            writer.writerow(["今日未检查存储", "", "", ""])
        writer.writerow([])  # 空行分隔

        # Section 3: 超出配额进程记录
        writer.writerow(["# 三、超出配额进程记录"])
        writer.writerow(
            ["时间戳", "类型", "用户", "PID", "进程名", "conda环境", "使用量", "配额"]
        )
        if violation_records:
            for rec in violation_records:
                writer.writerow(
                    [
                        rec["时间戳"],
                        rec["类型"],
                        rec["用户"],
                        rec["PID"],
                        rec["进程名"],
                        rec["conda环境"],
                        rec["使用量"],
                        rec["配额"],
                    ]
                )
        else:
            writer.writerow(["今日无超额进程", "", "", "", "", "", "", ""])

    logger.info(f"[日报] CSV 报告已导出: {report_path}")
    return str(report_path)


# ============================================================
# 主循环
# ============================================================
def main():
    # ---- 加载配置 ----
    config_path = None
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    config = load_config(config_path)

    gpu_limit = config["gpu_memory_limit_mb"]
    cpu_limit = config["cpu_limit_cores"]
    storage_path = config["storage_path"]
    storage_limit = config["storage_limit_gb"]
    check_interval = config["check_interval_seconds"]
    heartbeat_interval = config["heartbeat_interval_minutes"]
    report_time_str = config["report_time"]  # "21:00"

    logger.info("=" * 60)
    logger.info("工作站监控脚本启动")
    logger.info(f"  GPU显存配额: {gpu_limit} MB/人")
    logger.info(f"  CPU核心配额: {cpu_limit} 核/人")
    logger.info(f"  存储路径:     {storage_path}")
    logger.info(f"  存储配额:     {storage_limit} GB/人")
    logger.info(f"  检查间隔:     {check_interval} 秒")
    logger.info(f"  心跳间隔:     {heartbeat_interval} 分钟")
    logger.info(f"  日报时间:     {report_time_str}")
    logger.info("=" * 60)

    # ---- 初始化 ----
    heartbeat_mgr = HeartbeatManager()
    violation_records_today = []  # 当天所有超额记录
    latest_storage_records = []   # 最新一次存储检查结果

    last_heartbeat_time = datetime.min
    report_exported_today = False
    last_date = datetime.now().date()

    # 首次启动：初始化 CPU 采样（psutil 第一次 cpu_percent 返回 0）
    for proc in psutil.process_iter(["cpu_percent"]):
        pass
    time.sleep(1)

    # 启动时立即记录一次心跳
    heartbeat_mgr.record()
    last_heartbeat_time = datetime.now()

    logger.info("监控已启动，开始循环检查...")

    while True:
        now = datetime.now()
        current_date = now.date()

        # ---- 日期切换：清理昨天的数据 ----
        if current_date != last_date:
            logger.info(f"[新的一天] {current_date}")
            heartbeat_mgr.clear_old_records()
            violation_records_today.clear()
            latest_storage_records.clear()
            report_exported_today = False
            last_date = current_date

        # ---- GPU 显存检查 ----
        gpu_violations = check_gpu_memory(gpu_limit)
        violation_records_today.extend(gpu_violations)

        # ---- CPU 检查 ----
        cpu_violations = check_cpu_usage(cpu_limit)
        violation_records_today.extend(cpu_violations)

        # ---- 存储检查（每次循环都检查，保持最新数据） ----
        latest_storage_records = check_storage(storage_path, storage_limit)

        # ---- 心跳记录 ----
        elapsed_since_heartbeat = (now - last_heartbeat_time).total_seconds()
        if elapsed_since_heartbeat >= heartbeat_interval * 60:
            heartbeat_mgr.record()
            last_heartbeat_time = now

        # ---- 日报导出（每天到达 report_time 后导出一次） ----
        report_hour, report_minute = map(int, report_time_str.split(":"))
        report_target = now.replace(
            hour=report_hour, minute=report_minute, second=0, microsecond=0
        )
        if now >= report_target and not report_exported_today:
            # 导出前先做一次最新的存储检查
            latest_storage_records = check_storage(storage_path, storage_limit)
            export_daily_report(
                heartbeat_records=heartbeat_mgr.get_today_records(),
                storage_records=latest_storage_records,
                violation_records=violation_records_today,
            )
            report_exported_today = True

        # ---- 等待下次检查 ----
        time.sleep(check_interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("监控脚本已手动停止")
    except Exception as e:
        logger.exception(f"监控脚本异常退出: {e}")
        sys.exit(1)

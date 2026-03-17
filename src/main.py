# -*- coding: utf-8 -*-
"""
CLI 入口 - 分区AHP风险评估智能体
"""
import sys
import typer
from rich.console import Console
from pathlib import Path
import logging

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.graph.graph import run_risk_assessment

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

app = typer.Typer()
console = Console()


@app.command()
def run(
    description: str = typer.Option(..., "--description", "-d", help="暴雨场景描述"),
    fishnet: str = typer.Option(..., "--fishnet", "-f", help="渔网数据路径 (ArcMap 处理好的 7 因子)"),
    water_points: str = typer.Option(None, "--water-points", "-w", help="历史积水点 CSV 路径 (可选)"),
    output: str = typer.Option("data/output", "--output", "-o", help="输出目录")
):
    """运行分区AHP风险评估（空间变权）"""
    console.print("[bold blue]🚀 启动分区AHP风险评估智能体...[/bold blue]")
    console.print(f"[yellow]📝 场景: {description}[/yellow]")
    console.print(f"[yellow]🗺️ 渔网: {fishnet}[/yellow]")
    console.print(f"[cyan]📍 模式: 分区 AHP (空间变权)[/cyan]")
    if water_points:
        console.print(f"[yellow]💧 积水点: {water_points}[/yellow]")
    console.print()

    result = run_risk_assessment(
        user_description=description,
        fishnet_path=fishnet,
        output_dir=output,
        water_points_path=water_points
    )

    for msg in result.get("messages", []):
        console.print(msg.content)

    console.print(f"\n[bold green]✅ 完成! 结果保存在: {output}[/bold green]")


@app.command()
def demo(
    fishnet: str = typer.Option(..., "--fishnet", "-f", help="渔网数据路径 (ArcMap 处理好的 7 因子)"),
    water_points: str = typer.Option(None, "--water-points", "-w", help="历史积水点 CSV 路径 (可选)"),
    output: str = typer.Option("data/output", "--output", "-o", help="输出目录")
):
    """使用默认场景描述运行演示"""
    description = (
        "郑州市遭遇特大暴雨，24小时降雨量超过500mm，主城区严重内涝，"
        "交通中断，大量居民受困。地形低洼地区积水严重，不透水地表面积大，"
        "植被覆盖率低，排水系统瘫痪。人口密集区域风险较高，"
        "主要道路积水导致交通瘫痪。"
    )

    console.print("[bold blue]🚀 启动分区AHP风险评估智能体 (演示模式)...[/bold blue]")
    console.print(f"[yellow]📝 场景: {description}[/yellow]")
    console.print(f"[yellow]🗺️ 渔网: {fishnet}[/yellow]")
    console.print(f"[cyan]📍 模式: 分区 AHP (空间变权)[/cyan]")
    if water_points:
        console.print(f"[yellow]💧 积水点: {water_points}[/yellow]")
    console.print()

    result = run_risk_assessment(
        user_description=description,
        fishnet_path=fishnet,
        output_dir=output,
        water_points_path=water_points
    )

    for msg in result.get("messages", []):
        console.print(msg.content)

    console.print(f"\n[bold green]✅ 完成! 结果保存在: {output}[/bold green]")


@app.command()
def version():
    """显示版本信息"""
    console.print("[bold]Risk Agent[/bold] - 分区AHP风险评估智能体")
    console.print("Version: [cyan]0.2.0[/cyan]")
    console.print("基于 LangChain + LangGraph")


if __name__ == "__main__":
    app()

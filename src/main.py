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
from config.path_config import OUTPUT_DIR, DEFAULT_WATER_POINTS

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
    water_points: str = typer.Option(None, "--water-points", "-w", help=f"历史积水点 CSV 路径 (默认: {DEFAULT_WATER_POINTS})"),
    output: str = typer.Option(str(OUTPUT_DIR), "--output", "-o", help="输出目录")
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
    water_points: str = typer.Option(None, "--water-points", "-w", help=f"历史积水点 CSV 路径 (默认: {DEFAULT_WATER_POINTS})"),
    output: str = typer.Option(str(OUTPUT_DIR), "--output", "-o", help="输出目录")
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
def run_with_rasters(
    description: str = typer.Option(..., "--description", "-d", help="暴雨场景描述"),
    boundary: str = typer.Option(..., "--boundary", "-b", help="行政区划SHP路径"),
    dem: str = typer.Option(..., "--dem", help="DEM栅格路径"),
    impervious: str = typer.Option(..., "--impervious", help="不透水栅格路径"),
    ndvi: str = typer.Option(..., "--ndvi", help="植被栅格路径"),
    twi: str = typer.Option(..., "--twi", help="湿度栅格路径"),
    population: str = typer.Option(..., "--population", help="人口栅格路径"),
    road: str = typer.Option(..., "--road", help="道路栅格路径"),
    rainfall: str = typer.Option(..., "--rainfall", help="降雨栅格路径"),
    grid_size: float = typer.Option(1000, "--grid-size", "-g", help="网格大小(米)"),
    water_points: str = typer.Option(None, "--water-points", "-w", help="历史积水点路径"),
    output: str = typer.Option(str(OUTPUT_DIR), "--output", "-o", help="输出目录")
):
    """从栅格数据生成渔网并运行风险评估"""
    console.print("[bold blue]🚀 启动GIS自动化风险评估...[/bold blue]")
    console.print(f"[yellow]📝 场景: {description}[/yellow]")
    console.print(f"[cyan]🗺️ 模式: 从栅格生成渔网（带行政区划裁剪）[/cyan]")
    console.print(f"[yellow]📐 网格大小: {grid_size}m[/yellow]")
    console.print(f"[yellow]🗺️ 行政区划: {boundary}[/yellow]")
    if water_points:
        console.print(f"[yellow]💧 积水点: {water_points}[/yellow]")
    console.print()

    raster_paths = {
        "dem": dem,
        "impervious": impervious,
        "ndvi": ndvi,
        "twi": twi,
        "population": population,
        "road": road,
        "rainfall": rainfall
    }

    result = run_risk_assessment(
        user_description=description,
        raster_data_paths=raster_paths,
        boundary_shp_path=boundary,
        grid_size=grid_size,
        output_dir=output,
        water_points_path=water_points
    )

    for msg in result.get("messages", []):
        console.print(msg.content)

    if result.get("error_message"):
        console.print(f"\n[bold red]❌ 错误: {result['error_message']}[/bold red]")
    else:
        console.print(f"\n[bold green]✅ 完成! 结果保存在: {output}[/bold green]")


@app.command()
def run_with_default_rasters(
    description: str = typer.Option(..., "--description", "-d", help="暴雨场景描述"),
    boundary: str = typer.Option(None, "--boundary", "-b", help="行政区划SHP路径（默认使用配置文件）"),
    grid_size: float = typer.Option(1000, "--grid-size", "-g", help="网格大小(米)"),
    water_points: str = typer.Option(None, "--water-points", "-w", help="历史积水点路径"),
    output: str = typer.Option(str(OUTPUT_DIR), "--output", "-o", help="输出目录")
):
    """使用rawdata中的默认数据运行风险评估（开发测试用）"""
    from config.gis_config import DEFAULT_RASTER_PATHS, DEFAULT_BOUNDARY_PATH

    # 如果用户没有指定边界，使用配置文件中的默认值
    if boundary is None:
        boundary = DEFAULT_BOUNDARY_PATH

    console.print("[bold blue]🚀 启动GIS自动化风险评估 (使用rawdata默认数据)...[/bold blue]")
    console.print(f"[yellow]📝 场景: {description}[/yellow]")
    console.print(f"[cyan]🗺️ 模式: 从栅格生成渔网 (rawdata默认数据)[/cyan]")
    console.print(f"[yellow]📐 网格大小: {grid_size}m[/yellow]")
    console.print(f"[yellow]🗺️ 行政区划: {boundary}[/yellow]")
    if water_points:
        console.print(f"[yellow]💧 积水点: {water_points}[/yellow]")
    console.print()

    result = run_risk_assessment(
        user_description=description,
        raster_data_paths=DEFAULT_RASTER_PATHS,
        boundary_shp_path=boundary,
        grid_size=grid_size,
        output_dir=output,
        water_points_path=water_points
    )

    for msg in result.get("messages", []):
        console.print(msg.content)

    if result.get("error_message"):
        console.print(f"\n[bold red]❌ 错误: {result['error_message']}[/bold red]")
    else:
        console.print(f"\n[bold green]✅ 完成! 结果保存在: {output}[/bold green]")


@app.command()
def version():
    """显示版本信息"""
    console.print("[bold]Risk Agent[/bold] - 分区AHP风险评估智能体")
    console.print("Version: [cyan]0.2.0[/cyan]")
    console.print("基于 LangChain + LangGraph")


if __name__ == "__main__":
    app()

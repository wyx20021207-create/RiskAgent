#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import json
import random
import logging
from pathlib import Path
from datetime import datetime
from urllib.parse import quote_plus

# --- Selenium ---
from selenium import webdriver
from selenium.webdriver.edge.service import Service as EdgeService
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException

# --- 自动驱动管理 ---
from webdriver_manager.microsoft import EdgeChromiumDriverManager

# --- 数据处理 ---
import pandas as pd

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class WeiboMobileCrawler:
    def __init__(self, headless=False):
        """初始化爬虫"""
        opts = EdgeOptions()
        # 使用移动端UA
        opts.add_argument(
            "user-agent=Mozilla/5.0 (iPhone; CPU iPhone OS 14_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148")
        if headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--disable-blink-features=AutomationControlled")

        try:
            service = EdgeService(EdgeChromiumDriverManager().install())
            self.driver = webdriver.Edge(service=service, options=opts)
            self.driver.set_window_size(412, 915)  # 模拟手机尺寸
            self.wait = WebDriverWait(self.driver, 10)
            self.results = []
            self.seen_urls = set()
            logging.info("浏览器启动成功！")
        except Exception as e:
            logging.error(f"浏览器启动失败: {e}", exc_info=True)
            raise

    def manual_login(self):
        """
        引导用户手动登录微博手机版
        """
        logging.info("正在打开微博手机版登录页面...")
        self.driver.get('https://m.weibo.cn/')

        print("\n" + "=" * 50)
        print("请在弹出的浏览器窗口中手动登录您的微博账号。")
        input("登录成功后，请回到此窗口，按【回车键】继续...")
        print("=" * 50 + "\n")
        logging.info("用户确认登录，脚本继续执行。")

    def search(self, keywords, city, start_date, end_date):
        """
        根据关键词列表进行搜索
        keywords: 关键词列表
        city: 城市名
        start_date/end_date: YYYY-MM-DD 格式的字符串
        """
        # 微博手机版不支持在URL中直接指定日期，需要在爬取时进行过滤
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59)

        for keyword in keywords:
            query = f"{city} {keyword}"
            search_url = f'https://m.weibo.cn/search?containerid=100103type%3D1%26q%3D{quote_plus(query)}'

            logging.info(f"\n--- 开始搜索: '{query}' ---")
            self.driver.get(search_url)
            time.sleep(random.uniform(2, 4))

            self.scroll_and_extract(start_dt, end_dt)

    def scroll_and_extract(self, start_dt, end_dt):
        """滚动页面并提取数据"""
        max_scrolls = 50  # 每个关键词最多滚动50次
        scroll_count = 0
        last_height = self.driver.execute_script("return document.body.scrollHeight")

        while scroll_count < max_scrolls:
            try:
                # 等待卡片加载
                cards = self.wait.until(
                    EC.presence_of_all_elements_located((By.CSS_SELECTOR, "div.card.m-panel.card9"))
                )
                logging.info(f"当前页面找到 {len(cards)} 个微博卡片。")

                reached_end_date = False
                for card in cards:
                    try:
                        # 检查是否已处理
                        url_tag = card.find_element(By.CSS_SELECTOR, "a[href*='/detail/']")
                        url = url_tag.get_attribute('href')
                        if url in self.seen_urls:
                            continue

                        # 解析时间
                        time_str = card.find_element(By.CSS_SELECTOR, "span.time").text
                        post_dt = self._parse_weibo_time(time_str)

                        if post_dt is None: continue

                        # 日期过滤
                        if post_dt < start_dt:
                            reached_end_date = True
                            break
                        if post_dt > end_dt:
                            continue

                        # 解析数据
                        self.process_card(card, url, post_dt)
                        self.seen_urls.add(url)

                    except (NoSuchElementException, StaleElementReferenceException):
                        continue  # 元素可能已变化或消失，跳过
                    except Exception as e:
                        logging.warning(f"处理卡片时出错: {e}")

                if reached_end_date:
                    logging.info("已达到设定的开始日期，停止当前关键词的滚动。")
                    break

                # --- 滚动 ---
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                scroll_count += 1
                logging.info(f"完成第 {scroll_count} 次滚动...")
                time.sleep(random.uniform(3, 5))  # 等待新内容加载

                new_height = self.driver.execute_script("return document.body.scrollHeight")
                if new_height == last_height:
                    logging.info("已滚动到底部，没有更多内容。")
                    break
                last_height = new_height

            except TimeoutException:
                logging.warning("页面加载超时，未找到微博卡片。")
                break

    def process_card(self, card_element, url, post_dt):
        """处理单个微博卡片，提取信息"""
        try:
            username = card_element.find_element(By.CSS_SELECTOR, "h3.m-text-cut").text
            content = card_element.find_element(By.CSS_SELECTOR, "div.weibo-text").text

            # 手机版无转发评论点赞数，需进入详情页获取，为简化，此处设为0
            repost_count, comment_count, like_count = "0", "0", "0"

            weibo_data = {
                'url': url,
                'text': content,
                'user': username,
                'created_at': post_dt.isoformat(),
                'repost_count': repost_count,
                'comment_count': comment_count,
                'like_count': like_count,
            }
            self.results.append(weibo_data)
            logging.info(f"已保存: {username} - {content[:30]}...")
        except Exception as e:
            logging.error(f"解析卡片失败: {url} - {e}")

    def _parse_weibo_time(self, time_str):
        """解析微博的相对时间"""
        now = datetime.now()
        if '分钟前' in time_str:
            minutes = int(time_str.split('分钟前')[0])
            return now - timedelta(minutes=minutes)
        if '小时前' in time_str:
            hours = int(time_str.split('小时前')[0])
            return now - timedelta(hours=hours)
        if '昨天' in time_str:
            # 格式如 "昨天 15:30"
            time_part = time_str.split(' ')[1]
            h, m = map(int, time_part.split(':'))
            return now - timedelta(days=1).replace(hour=h, minute=m)
        if '-' in time_str and len(time_str) == 5:  # "07-20"
            month, day = map(int, time_str.split('-'))
            return datetime(now.year, month, day)
        try:
            # "2021-07-20"
            return datetime.strptime(time_str, '%Y-%m-%d')
        except ValueError:
            return None

    def save_to_file(self, filename='weibo_data.json'):
        """保存数据到JSON文件"""
        output_path = Path(filename)
        logging.info(f"\n数据保存中，共 {len(self.results)} 条...")
        with output_path.open('w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=4)
        logging.info(f"数据成功保存至: {output_path}")

    def close(self):
        """关闭浏览器"""
        if self.driver:
            self.driver.quit()
            logging.info("浏览器已关闭。")


# --- 使用示例 ---
if __name__ == '__main__':
    # --- 配置区 ---
    SEARCH_KEYWORDS = [
        "内涝", "积水", "水淹", "暴雨", "洪水", "淹没", "排水", "水灾"
    ]
    CITY = '郑州'
    START_DATE = '2021-07-20'
    END_DATE = '2021-07-26'
    OUTPUT_FILE = 'zhengzhou_rainstorm_weibo_mobile.json'

    crawler = None
    try:
        # 1. 初始化爬虫
        crawler = WeiboMobileCrawler(headless=False)  # 改为 True 可在后台运行

        # 2. 手动登录
        crawler.manual_login()

        # 3. 执行搜索和爬取
        crawler.search(SEARCH_KEYWORDS, CITY, START_DATE, END_DATE)

        # 4. 保存结果
        crawler.save_to_file(OUTPUT_FILE)

    except Exception as e:
        logging.error(f"程序主流程发生严重错误: {e}", exc_info=True)
    finally:
        # 5. 关闭浏览器
        if crawler:
            crawler.close()
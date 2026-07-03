import os
import logging
import json
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime
from openai import OpenAI
from playwright.async_api import async_playwright, Browser, Page, BrowserContext
import asyncio

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

class MobileBrowserAgent:
    """AI-powered mobile browser agent for web automation and content extraction."""
    
    # Mobile device presets
    MOBILE_DEVICES = {
        "iphone_12": {
            "name": "iPhone 12",
            "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 15_0 like Mac OS X) AppleWebKit/605.1.15",
            "viewport": {"width": 390, "height": 844},
            "device_scale_factor": 3,
        },
        "iphone_se": {
            "name": "iPhone SE",
            "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 14_0 like Mac OS X) AppleWebKit/605.1.15",
            "viewport": {"width": 375, "height": 667},
            "device_scale_factor": 2,
        },
        "pixel_5": {
            "name": "Pixel 5",
            "user_agent": "Mozilla/5.0 (Linux; Android 11) AppleWebKit/537.36",
            "viewport": {"width": 393, "height": 851},
            "device_scale_factor": 2.75,
        },
        "galaxy_s21": {
            "name": "Galaxy S21",
            "user_agent": "Mozilla/5.0 (Linux; Android 12) AppleWebKit/537.36",
            "viewport": {"width": 360, "height": 800},
            "device_scale_factor": 3,
        },
    }

    def __init__(self, device: str = "iphone_12", headless: bool = True, output_dir: str = "./mobile_browser_output"):
        """
        Initialize the mobile browser agent.
        
        Args:
            device: Mobile device preset (iphone_12, iphone_se, pixel_5, galaxy_s21)
            headless: Run browser in headless mode
            output_dir: Directory for screenshots and logs
        """
        self.device = device
        self.headless = headless
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.session_log = []
        
        if device not in self.MOBILE_DEVICES:
            raise ValueError(f"Unknown device: {device}. Available: {list(self.MOBILE_DEVICES.keys())}")
        
        self.device_config = self.MOBILE_DEVICES[device]
        logger.info(f"Initialized mobile browser agent for {self.device_config['name']}")

    async def launch_browser(self):
        """Launch Playwright browser with mobile configuration."""
        try:
            logger.info("Launching mobile browser...")
            playwright = await async_playwright().start()
            
            self.browser = await playwright.chromium.launch(headless=self.headless)
            self.context = await self.browser.new_context(
                user_agent=self.device_config["user_agent"],
                viewport=self.device_config["viewport"],
                device_scale_factor=self.device_config["device_scale_factor"],
                is_mobile=True,
                has_touch=True,
            )
            
            self.page = await self.context.new_page()
            logger.info(f"Browser launched: {self.device_config['name']}")
            return self.page
        except Exception as e:
            logger.error(f"Error launching browser: {e}")
            raise

    async def navigate_to(self, url: str, wait_time: int = 5) -> bool:
        """Navigate to a URL and wait for page load."""
        try:
            logger.info(f"Navigating to {url}...")
            await self.page.goto(url, wait_until="networkidle", timeout=wait_time * 1000)
            self.session_log.append({
                "action": "navigate",
                "url": url,
                "timestamp": datetime.now().isoformat(),
                "success": True
            })
            logger.info(f"Successfully navigated to {url}")
            return True
        except Exception as e:
            logger.error(f"Error navigating to {url}: {e}")
            self.session_log.append({
                "action": "navigate",
                "url": url,
                "timestamp": datetime.now().isoformat(),
                "success": False,
                "error": str(e)
            })
            return False

    async def extract_content(self) -> Dict[str, Any]:
        """Extract page content, metadata, and structure."""
        try:
            logger.info("Extracting page content...")
            
            content = {
                "url": self.page.url,
                "title": await self.page.title(),
                "timestamp": datetime.now().isoformat(),
                "text": await self.page.evaluate("() => document.body.innerText"),
                "links": await self.page.evaluate("""
                    () => Array.from(document.querySelectorAll('a')).map(a => ({
                        text: a.innerText,
                        href: a.href
                    }))
                """),
                "images": await self.page.evaluate("""
                    () => Array.from(document.querySelectorAll('img')).map(img => ({
                        src: img.src,
                        alt: img.alt
                    }))
                """),
                "buttons": await self.page.evaluate("""
                    () => Array.from(document.querySelectorAll('button')).map(btn => ({
                        text: btn.innerText,
                        class: btn.className
                    }))
                """),
            }
            
            logger.info(f"Extracted content from {content['url']}")
            return content
        except Exception as e:
            logger.error(f"Error extracting content: {e}")
            return {"error": str(e)}

    async def ai_analyze_page(self, task: str) -> str:
        """Use AI to analyze the current page and suggest actions."""
        try:
            logger.info(f"AI analyzing page for task: {task}")
            
            content = await self.extract_content()
            
            prompt = f"""
            You are a mobile browser automation assistant. Analyze this page content and help with the following task:
            
            Task: {task}
            
            Page Title: {content.get('title', 'N/A')}
            Page URL: {content.get('url', 'N/A')}
            
            Available Links: {json.dumps(content.get('links', [])[:10])}
            Available Buttons: {json.dumps(content.get('buttons', [])[:10])}
            
            Page Text (first 1000 chars): {content.get('text', '')[:1000]}
            
            Provide a concise analysis and next steps to complete the task.
            """
            
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500
            )
            
            analysis = response.choices[0].message.content
            self.session_log.append({
                "action": "ai_analyze",
                "task": task,
                "timestamp": datetime.now().isoformat(),
                "analysis": analysis
            })
            
            logger.info("AI analysis complete")
            return analysis
        except Exception as e:
            logger.error(f"Error during AI analysis: {e}")
            return f"Error: {str(e)}"

    async def click_element(self, selector: str) -> bool:
        """Click an element by CSS selector."""
        try:
            logger.info(f"Clicking element: {selector}")
            await self.page.click(selector)
            await self.page.wait_for_load_state("networkidle")
            
            self.session_log.append({
                "action": "click",
                "selector": selector,
                "timestamp": datetime.now().isoformat(),
                "success": True
            })
            return True
        except Exception as e:
            logger.error(f"Error clicking element {selector}: {e}")
            return False

    async def fill_input(self, selector: str, text: str) -> bool:
        """Fill an input field with text."""
        try:
            logger.info(f"Filling input {selector} with text")
            await self.page.fill(selector, text)
            
            self.session_log.append({
                "action": "fill_input",
                "selector": selector,
                "timestamp": datetime.now().isoformat(),
                "success": True
            })
            return True
        except Exception as e:
            logger.error(f"Error filling input {selector}: {e}")
            return False

    async def scroll(self, direction: str = "down", amount: int = 3) -> bool:
        """Scroll the page."""
        try:
            logger.info(f"Scrolling {direction}")
            for _ in range(amount):
                if direction == "down":
                    await self.page.keyboard.press("PageDown")
                elif direction == "up":
                    await self.page.keyboard.press("PageUp")
                await asyncio.sleep(0.5)
            
            self.session_log.append({
                "action": "scroll",
                "direction": direction,
                "amount": amount,
                "timestamp": datetime.now().isoformat()
            })
            return True
        except Exception as e:
            logger.error(f"Error scrolling: {e}")
            return False

    async def take_screenshot(self, filename: Optional[str] = None) -> str:
        """Take a screenshot of the current page."""
        try:
            if filename is None:
                filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            
            screenshot_path = self.output_dir / filename
            await self.page.screenshot(path=str(screenshot_path))
            logger.info(f"Screenshot saved: {screenshot_path}")
            return str(screenshot_path)
        except Exception as e:
            logger.error(f"Error taking screenshot: {e}")
            return ""

    async def automate_task(self, task_description: str, steps: List[Dict[str, Any]]) -> bool:
        """Execute an automated task with predefined steps."""
        try:
            logger.info(f"Executing task: {task_description}")
            
            for i, step in enumerate(steps, 1):
                action = step.get("action")
                logger.info(f"Step {i}: {action}")
                
                if action == "navigate":
                    await self.navigate_to(step["url"])
                elif action == "click":
                    await self.click_element(step["selector"])
                elif action == "fill":
                    await self.fill_input(step["selector"], step["text"])
                elif action == "scroll":
                    await self.scroll(step.get("direction", "down"), step.get("amount", 3))
                elif action == "screenshot":
                    await self.take_screenshot(step.get("filename"))
                elif action == "wait":
                    await asyncio.sleep(step.get("seconds", 2))
                
                await asyncio.sleep(1)
            
            logger.info("Task completed successfully")
            return True
        except Exception as e:
            logger.error(f"Error executing task: {e}")
            return False

    async def save_session_log(self) -> str:
        """Save the session log to a JSON file."""
        try:
            log_path = self.output_dir / f"session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_path, "w") as f:
                json.dump(self.session_log, f, indent=2)
            logger.info(f"Session log saved: {log_path}")
            return str(log_path)
        except Exception as e:
            logger.error(f"Error saving session log: {e}")
            return ""

    async def close_browser(self):
        """Close the browser and cleanup."""
        try:
            if self.page:
                await self.page.close()
            if self.context:
                await self.context.close()
            if self.browser:
                await self.browser.close()
            logger.info("Browser closed")
        except Exception as e:
            logger.error(f"Error closing browser: {e}")


async def main():
    """Example usage of the mobile browser agent."""
    agent = MobileBrowserAgent(device="iphone_12", headless=False)
    
    try:
        # Launch browser
        await agent.launch_browser()
        
        # Example workflow: Search and analyze
        await agent.navigate_to("https://www.google.com")
        await agent.take_screenshot("google_home.png")
        
        # Get AI analysis
        analysis = await agent.ai_analyze_page("Search for 'mobile AI agents'")
        print(f"\n✅ AI Analysis:\n{analysis}\n")
        
        # Save session log
        log_path = await agent.save_session_log()
        print(f"✅ Session log saved: {log_path}")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
    finally:
        await agent.close_browser()


if __name__ == "__main__":
    asyncio.run(main())

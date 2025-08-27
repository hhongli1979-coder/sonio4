#!/bin/bash

# Bark 消息发送脚本
# 使用方法: ./send_bark_message.sh "你的key" "标题" "内容"
BARK_KEY="${1:-DM4kSUFaw33Sy7iFe4ujXM}"
TITLE="${2:-Air文档优化完成}"
BODY="${3:-文档优化已完成，Token减少65.1%}"

# Bark API 地址
BARK_URL="https://api.day.app"

# URL 编码函数
urlencode() {
    python3 -c "import urllib.parse; print(urllib.parse.quote('$1'))"
}

# 编码标题和内容
ENCODED_TITLE=$(urlencode "$TITLE")
ENCODED_BODY=$(urlencode "$BODY")

# 构建完整的消息内容
MESSAGE="## 📊 文档优化结果

### Token 统计对比
| 版本 | Token数 | 优化比例 |
|------|---------|----------|
| **原始文档** | 3,567 | - |
| **优化文档** | 1,243 | **减少 65.1%** |

### 优化亮点
✅ Token减少 2,324个
✅ 文档体积减少 62.5%
✅ 保留所有关键信息

### 文件位置
优化文档：basic_docs_v2.md"

ENCODED_MESSAGE=$(urlencode "$MESSAGE")

# 发送请求
echo "正在发送 Bark 通知..."
RESPONSE=$(curl -s -X GET "${BARK_URL}/${BARK_KEY}/${ENCODED_TITLE}/${ENCODED_MESSAGE}?group=Air编译器&isArchive=1")

# 检查响应
if echo "$RESPONSE" | grep -q '"code":200'; then
    echo "✅ 消息发送成功！"
    echo "响应: $RESPONSE"
else
    echo "❌ 消息发送失败"
    echo "响应: $RESPONSE"
    echo ""
    echo "请确保："
    echo "1. 你已经在 iPhone 上安装了 Bark App"
    echo "2. 你已经获取了正确的设备 key"
    echo "3. 将脚本中的 YOUR_BARK_KEY_HERE 替换为你的实际 key"
fi
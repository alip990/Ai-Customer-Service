#!/bin/bash
# Test script to verify all mirrors are working

echo "=== Testing Iranian Mirrors ==="
echo ""

echo "1. Testing apt mirror (mirror.iranserver.com)..."
if curl -s --connect-timeout 5 http://mirror.iranserver.com > /dev/null; then
    echo "   ✅ APT mirror is accessible"
else
    echo "   ❌ APT mirror is NOT accessible"
fi

echo ""
echo "2. Testing pip mirror (lib.arvancloud.ir)..."
if curl -s --connect-timeout 5 https://lib.arvancloud.ir > /dev/null; then
    echo "   ✅ PIP mirror is accessible"
else
    echo "   ❌ PIP mirror is NOT accessible"
fi

echo ""
echo "3. Testing npm mirror (mirror.iranserver.com)..."
if curl -s --connect-timeout 5 http://mirror.iranserver.com/npm/ > /dev/null; then
    echo "   ✅ NPM mirror is accessible"
else
    echo "   ❌ NPM mirror is NOT accessible"
fi

echo ""
echo "4. Testing Docker mirror..."
if curl -s --connect-timeout 5 https://mirror.iranserver.com > /dev/null; then
    echo "   ✅ Docker mirror is accessible"
else
    echo "   ❌ Docker mirror is NOT accessible"
fi

echo ""
echo "5. Testing pip config..."
pip3 config list 2>&1 | grep -q "mirror.iranserver.com" && echo "   ✅ Pip config has Iranian mirror" || echo "   ❌ Pip config missing Iranian mirror"

echo ""
echo "6. Testing npm config..."
npm config get registry 2>&1 | grep -q "mirror.iranserver.com" && echo "   ✅ NPM config has Iranian mirror" || echo "   ❌ NPM config missing Iranian mirror"

echo ""
echo "7. Testing Docker config..."
grep -q "mirror.iranserver.com" /etc/docker/daemon.json 2>/dev/null && echo "   ✅ Docker config has Iranian mirror" || echo "   ❌ Docker config missing Iranian mirror"

echo ""
echo "=== Running Project Tests (without VPN) ==="
echo ""
echo "LangGraph Service Tests:"
cd /home/alireza/codes/smartech/fullstack-demo-chatbot/services/langgraph && PYTHONPATH=src python3 -m pytest tests/ -q 2>&1 | tail -1

echo ""
echo "Bale Gateway Service Tests:"
cd /home/alireza/codes/smartech/fullstack-demo-chatbot/services/bale-gateway && PYTHONPATH=src python3 -m pytest tests/ -q 2>&1 | tail -1

echo ""
echo "=== Setup Complete ==="
echo "You can now run the project without VPN!"
echo "Run: cd /home/alireza/codes/smartech/fullstack-demo-chatbot && docker-compose up"

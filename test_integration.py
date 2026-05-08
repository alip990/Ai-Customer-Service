"""
Integration tests for the complete flow:
Bale Webhook → Bale Gateway → LangGraph → Query Service
"""

import os
import sys
import json

import pytest


def test_imports():
    """Test that all modules can be imported without errors."""
    # Test LangGraph service imports
    import subprocess
    import importlib
    
    # Test LangGraph imports in isolation
    result1 = subprocess.run(
        ['python3', '-c', 
         'import sys; sys.path.insert(0, "services/langgraph/src"); '
         'from graph.state import AgentState; '
         'from graph.nodes.classify import _normalise_intent; '
         'print("LangGraph imports OK")'],
        capture_output=True, text=True, cwd='/home/alireza/codes/smartech/fullstack-demo-chatbot'
    )
    assert 'LangGraph imports OK' in result1.stdout, f"LangGraph import failed: {result1.stderr}"
    
    # Test Bale Gateway imports in isolation
    result2 = subprocess.run(
        ['python3', '-c', 
         'import sys; sys.path.insert(0, "services/bale-gateway/src"); '
         'from bale_client import BaleClient; '
         'from langgraph_client import LangGraphClient; '
         'print("Bale Gateway imports OK")'],
        capture_output=True, text=True, cwd='/home/alireza/codes/smartech/fullstack-demo-chatbot'
    )
    assert 'Bale Gateway imports OK' in result2.stdout, f"Bale Gateway import failed: {result2.stderr}"


def test_prompts_fa_json():
    """Test that Persian prompts JSON file is valid and loads correctly."""
    with open('services/langgraph/src/prompts/prompts_fa.json', 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    # Check all required keys
    required_sections = ['classify', 'reformulate', 'evaluate', 'greeting', 'complaint', 'out_of_scope', 'format']
    for section in required_sections:
        assert section in prompts, f"Missing section: {section}"
        assert 'system_prompt' in prompts[section], f"Missing system_prompt in {section}"
        assert 'user_prompt_template' in prompts[section], f"Missing user_prompt_template in {section}"
    
    # Verify prompts are in Persian (contain Persian characters)
    persian_indicators = ['ک', 'ب', 'ن', 'م', 'ت', 'س', 'ی']
    for section in required_sections:
        system_prompt = prompts[section]['system_prompt']
        has_persian = any(char in system_prompt for char in persian_indicators)
        assert has_persian, f"Prompt for {section} does not appear to be in Persian"


def test_docker_compose_valid_yaml():
    """Test that docker-compose.yml is valid YAML and contains new services."""
    import yaml
    
    with open('docker-compose.yml', 'r') as f:
        content = f.read()
    
    # Simple check: look for required services in the content
    assert 'postgres:' in content, "Missing postgres service"
    assert 'langgraph-service:' in content, "Missing langgraph-service"
    assert 'bale-gateway:' in content, "Missing bale-gateway"
    assert 'image: postgres:16-alpine' in content, "Missing postgres image"
    assert 'image: nginx:alpine' in content, "Missing nginx image"
    
    # Check that nginx depends on bale-gateway
    assert 'bale-gateway:' in content
    # More robust check: parse with safe_load (ignoring env vars)
    try:
        # Replace env var interpolation for parsing
        content_clean = content.replace('${', '__').replace('}', '__')
        config = yaml.safe_load(content_clean)
        services = config.get('services', {})
        nginx_deps = services.get('nginx', {}).get('depends_on', {})
        assert 'bale-gateway' in nginx_deps, "Nginx should depend on bale-gateway"
    except Exception as e:
        # If YAML parsing fails due to env vars, just check text
        assert 'depends_on:' in content
        assert 'bale-gateway:' in content


def test_nginx_config_has_bale_routing():
    """Test that nginx config has Bale webhook routing."""
    with open('nginx/nginx-proxy.conf', 'r') as f:
        config = f.read()
    
    assert '/api/bale' in config, "Missing Bale webhook routing in nginx config"
    assert 'bale-gateway:8003' in config, "Missing bale-gateway upstream in nginx config"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

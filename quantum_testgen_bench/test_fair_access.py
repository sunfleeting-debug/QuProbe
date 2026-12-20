import pytest
from unittest.mock import patch
import requests
from fair_access import check,BASE

ENV={"OPENAI_BASE_URL":BASE,"OPENAI_API_KEY":"placeholder","OPENAI_MODEL":"DeepSeek"}

@pytest.mark.parametrize("code,media,status",[(403,"text/html","blocked"),(200,"text/html","blocked"),
    (302,"","blocked"),(429,"","blocked"),(200,"application/json","reachable"),(405,"application/json","inconclusive")])
def test_read_only(code,media,status):
    with patch("requests.Session.get") as get:
        get.return_value.status_code=code
        get.return_value.headers={"Content-Type":media}
        result=check(ENV)
        assert result["status"]==status
        assert get.call_count==1 and get.call_args.kwargs["allow_redirects"] is False
        assert "placeholder" not in str(result)

def test_no_credential_forwarding():
    with patch("requests.Session.get") as get:
        assert check(dict(ENV,OPENAI_BASE_URL="https://example.invalid"))["status"]=="configuration"
        get.assert_not_called()
        get.side_effect=requests.Timeout("placeholder")
        assert check(ENV)==dict(status="network_error",error="Timeout")

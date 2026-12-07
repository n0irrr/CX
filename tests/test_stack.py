import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

from infra.stack import CxPipelineStack


def _template(**context) -> Template:
    app = cdk.App(context={"budget_email": "test@example.com", **context})
    return Template.from_stack(CxPipelineStack(app, "Test", env=cdk.Environment(region="ap-southeast-1")))


def test_pipeline_resources():
    t = _template()
    for handler in ("validator.handler", "classifier.handler"):
        t.has_resource_properties(
            "AWS::Lambda::Function",
            {"Handler": handler, "Runtime": "python3.12", "DeadLetterConfig": Match.any_value()},
        )
    t.resource_count_is("AWS::Lambda::Alias", 2)
    t.resource_count_is("AWS::Glue::Table", 2)
    t.resource_count_is("AWS::Budgets::Budget", 1)


def test_canary_deployments_with_alarm_rollback():
    t = _template()
    t.resource_count_is("AWS::CodeDeploy::DeploymentGroup", 2)
    t.has_resource_properties(
        "AWS::CodeDeploy::DeploymentGroup",
        {
            "DeploymentConfigName": "CodeDeployDefault.LambdaCanary10Percent5Minutes",
            "AlarmConfiguration": {"Enabled": True, "Alarms": Match.any_value()},
            "AutoRollbackConfiguration": {
                "Enabled": True,
                "Events": Match.array_with(["DEPLOYMENT_STOP_ON_ALARM"]),
            },
        },
    )


def test_bucket_is_locked_down():
    _template().has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            }
        },
    )


def _bedrock_statements(t: Template) -> list:
    return [
        st
        for policy in t.find_resources("AWS::IAM::Policy").values()
        for st in policy["Properties"]["PolicyDocument"]["Statement"]
        if st["Action"] == "bedrock:InvokeModel"
    ]


def test_rules_only_mode_drops_bedrock_access():
    assert _bedrock_statements(_template())
    t = _template(llm_enabled="false")
    assert not _bedrock_statements(t)
    t.has_resource_properties(
        "AWS::Lambda::Function",
        {"Handler": "classifier.handler", "Environment": {"Variables": Match.object_like({"LLM_ENABLED": "false"})}},
    )


def test_quality_gate_runs_before_classifier_traffic_shift():
    t = _template()
    gate = t.find_resources("AWS::Lambda::Function", {"Properties": {"Handler": "quality_gate.handler"}})
    assert len(gate) == 1
    t.has_resource_properties("AWS::CodeDeploy::DeploymentGroup", {"DeploymentConfigName": Match.any_value()})
    t.has_resource(
        "AWS::Lambda::Alias",
        {
            "UpdatePolicy": {
                "CodeDeployLambdaAliasUpdate": Match.object_like({"BeforeAllowTrafficHook": Match.any_value()})
            }
        },
    )
    assert not _template(llm_enabled="false").find_resources(
        "AWS::Lambda::Function", {"Properties": {"Handler": "quality_gate.handler"}}
    )


def _gates(t: Template) -> dict:
    return t.find_resources("AWS::Lambda::Function", {"Properties": {"Handler": "quality_gate.handler"}})


@pytest.mark.parametrize(
    ("context", "bedrock", "gated"),
    [
        ({"classifier": "ml"}, False, True),
        ({"classifier": "hybrid"}, True, True),
        ({"classifier": "hybrid", "llm_enabled": "false"}, False, True),
    ],
)
def test_ml_modes(context, bedrock, gated):
    t = _template(**context)
    assert bool(_bedrock_statements(t)) is bedrock
    assert bool(_gates(t)) is gated
    t.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Handler": "classifier.handler",
            "Environment": {
                "Variables": Match.object_like(
                    {"CLASSIFIER_MODE": context["classifier"], "LLM_ENABLED": str(bedrock).lower()}
                )
            },
        },
    )


def test_unknown_classifier_mode_is_rejected():
    with pytest.raises(ValueError, match="classifier"):
        _template(classifier="svm")


def test_alerts_email_on_failures_and_quarantine_spikes():
    t = _template(alert_email="ops@example.com")
    t.has_resource_properties("AWS::SNS::Subscription", {"Protocol": "email", "Endpoint": "ops@example.com"})
    alarms = t.find_resources("AWS::CloudWatch::Alarm")
    assert len(alarms) == 5
    assert all(a["Properties"].get("AlarmActions") for a in alarms.values())


def test_streaming_is_opt_in():
    t = _template()
    t.resource_count_is("AWS::Kinesis::Stream", 0)
    t.resource_count_is("AWS::DynamoDB::Table", 0)


def test_streaming_consumer_handles_failures():
    t = _template(streaming="true")
    t.has_resource_properties("AWS::Kinesis::Stream", {"ShardCount": 1, "StreamEncryption": Match.any_value()})
    t.has_resource("AWS::Kinesis::Stream", {"DeletionPolicy": "Delete", "UpdateReplacePolicy": "Delete"})
    t.has_resource_properties("AWS::DynamoDB::Table", {"BillingMode": "PAY_PER_REQUEST"})
    t.has_resource_properties(
        "AWS::Lambda::EventSourceMapping",
        {
            "FunctionResponseTypes": ["ReportBatchItemFailures"],
            "BisectBatchOnFunctionError": True,
            "MaximumRetryAttempts": 10,
            "DestinationConfig": {"OnFailure": {"Destination": Match.any_value()}},
        },
    )
    t.has_resource_properties(
        "AWS::CloudWatch::Alarm",
        {"MetricName": "IteratorAge", "Threshold": 60000, "AlarmActions": Match.any_value()},
    )
    t.resource_count_is("AWS::Glue::Table", 4)


def test_classifier_alias_waits_for_hook_invoke_grant():
    t = _template()
    [alias] = [r for r in t.find_resources("AWS::Lambda::Alias").values() if "Classifier" in str(r)]
    deps = alias.get("DependsOn", [])
    assert any("ClassifierDeploymentServiceRole" in d and "Policy" in d for d in deps)

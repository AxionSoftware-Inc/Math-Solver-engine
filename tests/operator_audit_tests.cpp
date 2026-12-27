#include "opforge/atlas/loader.hpp"
#include "opforge/atlas/seed.hpp"
#include "opforge/numerics/operator_audit.hpp"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

int main() {
  using namespace opforge;

  numerics::OperatorAuditConfig seed_config;
  seed_config.operator_ids = {"op.gradient", "op.divergence", "op.curl.3d", "op.laplacian"};
  seed_config.max_resolution = 8;
  const auto seed_report = numerics::OperatorConsistencyAuditor{}.audit(
      atlas::make_vector_calculus_seed(), seed_config);
  assert(seed_report.passed());
  assert(seed_report.operators.size() == seed_config.operator_ids.size());
  assert(std::all_of(seed_report.operators.begin(), seed_report.operators.end(),
                     [](const auto& item) { return item.numerical_checked && item.status != "fail"; }));

  const auto atlas = atlas::AtlasLoader::load("atlas");
  numerics::OperatorAuditConfig profile_config;
  profile_config.max_resolution = 8;
  profile_config.strict_profile = true;
  const auto profile_report = numerics::OperatorConsistencyAuditor{}.audit(atlas, profile_config);
  assert(profile_report.passed());
  assert(profile_report.missing_operators.empty());
  assert(profile_report.operators.size() == numerics::pde_operator_profile().size());
  assert(std::any_of(profile_report.operators.begin(), profile_report.operators.end(),
                     [](const auto& item) { return item.id == "discrete.gradient" && item.numerical_checked; }));
  assert(std::any_of(profile_report.findings.begin(), profile_report.findings.end(),
                     [](const auto& finding) { return finding.code == "boundary_discrepancy_elevated"; }));
  auto warning_gate = profile_config;
  warning_gate.max_resolution = 8;
  warning_gate.fail_on_warning = true;
  assert(!numerics::OperatorConsistencyAuditor{}.audit(atlas, warning_gate).passed());

  const numerics::Grid evidence_grid{3, 8, 8, 8, 1.0 / 7.0};
  const auto reference = numerics::AnalyticReferenceSuite{}.make("discrete.gradient", evidence_grid);
  const auto evidence_output = numerics::NumericalExecutor{}.apply(
      "discrete.gradient", reference.input, numerics::BoundaryPolicy::OneSided, 17);
  const auto evidence_path = std::filesystem::temp_directory_path() / "opforge-operator-evidence.json";
  auto write_values = [](std::ostringstream& out, const std::vector<double>& values) {
    out << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
      if (index) out << ',';
      out << std::setprecision(17) << values[index];
    }
    out << ']';
  };
  std::ostringstream evidence;
  evidence << "{\"operator_id\":\"discrete.gradient\",\"source\":\"adapter-test\",\"boundary_policy\":\"one_sided\",\"ordering\":\"z-major-y-x-components\",\"grid\":{\"dimension\":3,\"nx\":8,\"ny\":8,\"nz\":8,\"step\":"
           << std::setprecision(17) << evidence_grid.step << "},\"input\":{\"kind\":\"scalar\",\"components\":1,\"values\":";
  write_values(evidence, reference.input.values);
  evidence << "},\"output\":{\"kind\":\"vector\",\"components\":3,\"values\":";
  write_values(evidence, evidence_output.output.values);
  evidence << "}}\n";
  { std::ofstream out(evidence_path); out << evidence.str(); }
  auto evidence_config = profile_config;
  evidence_config.evidence_path = evidence_path.string();
  const auto evidence_report = numerics::OperatorConsistencyAuditor{}.audit(atlas, evidence_config);
  assert(evidence_report.external_evidence.size() == 1);
  assert(evidence_report.external_evidence.front().status == "pass");
  assert(evidence_report.external_evidence.front().source == "adapter-test");
  assert(evidence_report.external_evidence.front().boundary_policy == "one_sided");
  assert(evidence_report.external_evidence.front().ordering == "z-major-y-x-components");

  auto template_config = profile_config;
  template_config.operator_ids = {"discrete.gradient"};
  const auto evidence_template_path = std::filesystem::temp_directory_path() / "opforge-operator-evidence-template.json";
  {
    std::ofstream out(evidence_template_path);
    out << numerics::export_external_evidence_template(template_config) << "\n";
  }
  auto template_audit_config = template_config;
  template_audit_config.evidence_path = evidence_template_path.string();
  const auto template_report = numerics::OperatorConsistencyAuditor{}.audit(atlas, template_audit_config);
  assert(template_report.external_evidence.size() == 1);
  assert(template_report.external_evidence.front().status == "fail");

  const auto invalid_evidence_path = std::filesystem::temp_directory_path() / "opforge-operator-evidence-invalid.json";
  {
    std::ostringstream invalid;
    invalid << "{\"operator_id\":\"discrete.gradient\",\"boundary_policy\":\"periodic\",\"grid\":{\"dimension\":3,\"nx\":8,\"ny\":8,\"nz\":8,\"step\":"
             << std::setprecision(17) << evidence_grid.step
             << "},\"input\":{\"kind\":\"scalar\",\"components\":1,\"values\":";
    write_values(invalid, reference.input.values);
    invalid << "},\"output\":{\"kind\":\"scalar\",\"components\":1,\"values\":";
    write_values(invalid, reference.input.values);
    invalid << "}}\n";
    std::ofstream out(invalid_evidence_path);
    out << invalid.str();
  }
  auto invalid_evidence_config = profile_config;
  invalid_evidence_config.evidence_path = invalid_evidence_path.string();
  const auto invalid_evidence_report = numerics::OperatorConsistencyAuditor{}.audit(atlas, invalid_evidence_config);
  assert(!invalid_evidence_report.passed());
  assert(std::any_of(invalid_evidence_report.findings.begin(), invalid_evidence_report.findings.end(),
                     [](const auto& finding) { return finding.code == "external_evidence_failed"; }));
  std::filesystem::remove(evidence_path);
  std::filesystem::remove(evidence_template_path);
  std::filesystem::remove(invalid_evidence_path);

  numerics::Grid grid{3, 8, 8, 8, 1.0 / 7.0};
  const auto input = numerics::scalar_grid(grid, [](double x, double y, double z) {
    return x * x + y * y + z * z;
  });
  const auto discrete_gradient = numerics::NumericalExecutor{}.apply("discrete.gradient", input, 17);
  assert(discrete_gradient.supported);
  assert(numerics::NumericalExecutor{}.convergence("discrete.gradient", 8, 17).passed);
  return 0;
}

#pragma once

#include "opforge/atlas/model.hpp"
#include "opforge/numerics/truth.hpp"

#include <string>
#include <vector>

namespace opforge::numerics {

enum class AuditSeverity { Info, Warning, Error };

struct OperatorAuditConfig {
  std::vector<std::string> operator_ids;
  int max_resolution{16};
  unsigned seed{17};
  bool run_numerics{true};
  bool strict_profile{false};
  bool fail_on_warning{false};
  std::string evidence_path;
};

struct AuditFinding {
  AuditSeverity severity{AuditSeverity::Info};
  std::string code;
  std::string operator_id;
  std::string message;
  std::string remediation;
};

struct OperatorAuditItem {
  std::string id, name, domain, codomain, status;
  bool continuous{false}, discrete{false}, numerical_supported{false};
  bool numerical_checked{false};
  NumericalTrustRecord numerical;
  std::vector<AuditFinding> findings;
};

struct DiscretizationAudit {
  std::string continuous_id, discrete_id, status, note;
  bool bridge_present{false};
  bool numerical_checked{false};
  RegionErrorSummary discrepancy;
};

struct ExternalEvidenceAudit {
  std::string source, operator_id, status, message;
  std::string boundary_policy{"one_sided"};
  std::string ordering{"z-major-y-x-components"};
  bool input_matches_reference{false};
  RegionErrorSummary analytic_error;
  RegionErrorSummary backend_discrepancy;
};

struct OperatorAuditReport {
  std::string profile{"pde.operator_consistency.v1"};
  std::vector<std::string> expected_operators;
  std::vector<std::string> missing_operators;
  std::vector<OperatorAuditItem> operators;
  std::vector<DiscretizationAudit> discretizations;
  std::vector<ExternalEvidenceAudit> external_evidence;
  std::vector<AuditFinding> findings;
  int max_resolution{16};
  bool numerical_checks_ran{false};
  bool fail_on_warning{false};

  bool passed() const;
  std::string export_text() const;
  std::string export_json() const;
};

class OperatorConsistencyAuditor {
public:
  OperatorAuditReport audit(const atlas::Atlas&, const OperatorAuditConfig& = {}) const;
};

std::vector<std::string> pde_operator_profile();
const char* to_string(AuditSeverity);
std::string export_external_evidence_template(const OperatorAuditConfig&);

}  // namespace opforge::numerics

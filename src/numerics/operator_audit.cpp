#include "opforge/numerics/operator_audit.hpp"

#include "opforge/atlas/loader.hpp"
#include "opforge/utility/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace opforge::numerics {
namespace {

struct DiscretizationPair {
  const char* continuous;
  const char* discrete;
};

const std::vector<DiscretizationPair>& discretization_pairs() {
  static const std::vector<DiscretizationPair> pairs{
      {"op.gradient", "discrete.gradient"},
      {"op.divergence", "discrete.divergence"},
      {"op.curl.3d", "discrete.curl"},
      {"op.laplacian", "discrete.laplacian"},
  };
  return pairs;
}

const DiscretizationPair* pair_for(const std::string& id) {
  for (const auto& pair : discretization_pairs()) {
    if (id == pair.continuous || id == pair.discrete) return &pair;
  }
  return nullptr;
}

bool has_builtin_numerical_backend(const std::string& id) {
  const auto canonical = canonical_operator_id(id);
  return canonical == "op.gradient" || canonical == "op.divergence" ||
         canonical == "op.curl.3d" || canonical == "op.laplacian" ||
         canonical == "op.jacobian" || canonical == "op.hessian";
}

bool has_relation(const atlas::OperatorRecord& record, atlas::RelationKind kind,
                  const std::string& target) {
  return std::any_of(record.relations.begin(), record.relations.end(),
                     [&](const auto& relation) {
                       return relation.kind == kind && relation.target_id == target;
                     });
}

void add_finding(OperatorAuditReport& report, OperatorAuditItem& item,
                 AuditSeverity severity, std::string code, std::string message,
                 std::string remediation = {}) {
  AuditFinding finding{severity, std::move(code), item.id, std::move(message),
                       std::move(remediation)};
  item.findings.push_back(finding);
  report.findings.push_back(std::move(finding));
}

void add_global_finding(OperatorAuditReport& report, AuditSeverity severity,
                        std::string code, std::string message,
                        std::string remediation = {}) {
  report.findings.push_back(
      {severity, std::move(code), {}, std::move(message), std::move(remediation)});
}

std::string status_for(const OperatorAuditItem& item) {
  if (std::any_of(item.findings.begin(), item.findings.end(), [](const auto& finding) {
        return finding.severity == AuditSeverity::Error;
      }))
    return "fail";
  if (std::any_of(item.findings.begin(), item.findings.end(), [](const auto& finding) {
        return finding.severity == AuditSeverity::Warning;
      }))
    return "warning";
  return "pass";
}

void append_finding_json(std::ostringstream& out, const AuditFinding& finding) {
  out << "{\"severity\":\"" << utility::json_escape(to_string(finding.severity))
      << "\",\"code\":\"" << utility::json_escape(finding.code)
      << "\",\"operator_id\":\"" << utility::json_escape(finding.operator_id)
      << "\",\"message\":\"" << utility::json_escape(finding.message)
      << "\",\"remediation\":\"" << utility::json_escape(finding.remediation)
      << "\"}";
}

struct JsonValue {
  enum class Kind { Null, Boolean, Number, String, Array, Object };
  Kind kind{Kind::Null};
  bool boolean{false};
  double number{0.0};
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

class JsonParser {
public:
  explicit JsonParser(const std::string& text) : text_(text) {}
  JsonValue parse() {
    auto value = parse_value();
    whitespace();
    if (position_ != text_.size()) fail("trailing data");
    return value;
  }
private:
  const std::string& text_;
  std::size_t position_{0};
  [[noreturn]] void fail(const std::string& reason) const {
    throw std::runtime_error("evidence JSON parse error at " + std::to_string(position_) + ": " + reason);
  }
  void whitespace() {
    while (position_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[position_]))) ++position_;
  }
  bool consume(char expected) {
    whitespace();
    if (position_ < text_.size() && text_[position_] == expected) { ++position_; return true; }
    return false;
  }
  JsonValue parse_value() {
    whitespace();
    if (position_ >= text_.size()) fail("unexpected end");
    switch (text_[position_]) {
      case '{': return parse_object();
      case '[': return parse_array();
      case '"': { JsonValue value; value.kind = JsonValue::Kind::String; value.string = parse_string(); return value; }
      case 't': return parse_literal("true", JsonValue::Kind::Boolean, true);
      case 'f': return parse_literal("false", JsonValue::Kind::Boolean, false);
      case 'n': return parse_literal("null", JsonValue::Kind::Null, false);
      default: return parse_number();
    }
  }
  JsonValue parse_literal(const char* literal, JsonValue::Kind kind, bool boolean) {
    const std::string expected(literal);
    if (text_.compare(position_, expected.size(), expected) != 0) fail("invalid literal");
    position_ += expected.size();
    JsonValue value; value.kind = kind; value.boolean = boolean; return value;
  }
  JsonValue parse_number() {
    const auto* begin = text_.c_str() + position_;
    char* end = nullptr;
    const double number = std::strtod(begin, &end);
    if (end == begin) fail("invalid number");
    position_ = static_cast<std::size_t>(end - text_.c_str());
    JsonValue value; value.kind = JsonValue::Kind::Number; value.number = number; return value;
  }
  std::string parse_string() {
    if (!consume('"')) fail("expected string");
    std::string value;
    while (position_ < text_.size()) {
      const char current = text_[position_++];
      if (current == '"') return value;
      if (current != '\\') { value.push_back(current); continue; }
      if (position_ >= text_.size()) fail("unfinished escape");
      const char escaped = text_[position_++];
      switch (escaped) {
        case '"': value.push_back('"'); break;
        case '\\': value.push_back('\\'); break;
        case '/': value.push_back('/'); break;
        case 'b': value.push_back('\b'); break;
        case 'f': value.push_back('\f'); break;
        case 'n': value.push_back('\n'); break;
        case 'r': value.push_back('\r'); break;
        case 't': value.push_back('\t'); break;
        default: fail("unsupported string escape");
      }
    }
    fail("unterminated string");
  }
  JsonValue parse_array() {
    if (!consume('[')) fail("expected array");
    JsonValue value; value.kind = JsonValue::Kind::Array;
    if (consume(']')) return value;
    while (true) {
      value.array.push_back(parse_value());
      if (consume(']')) return value;
      if (!consume(',')) fail("expected comma");
    }
  }
  JsonValue parse_object() {
    if (!consume('{')) fail("expected object");
    JsonValue value; value.kind = JsonValue::Kind::Object;
    if (consume('}')) return value;
    while (true) {
      const auto key = parse_string();
      if (!consume(':')) fail("expected colon");
      if (!value.object.emplace(key, parse_value()).second) fail("duplicate object key");
      if (consume('}')) return value;
      if (!consume(',')) fail("expected comma");
    }
  }
};

const JsonValue* json_member(const JsonValue& value, const std::string& name) {
  const auto found = value.object.find(name);
  return found == value.object.end() ? nullptr : &found->second;
}

std::string json_string(const JsonValue& value, const std::string& name) {
  const auto* member = json_member(value, name);
  return member && member->kind == JsonValue::Kind::String ? member->string : std::string{};
}

int json_integer(const JsonValue& value, const std::string& name, int fallback = 0) {
  const auto* member = json_member(value, name);
  return member && member->kind == JsonValue::Kind::Number ? static_cast<int>(member->number) : fallback;
}

double json_double(const JsonValue& value, const std::string& name, double fallback = 0.0) {
  const auto* member = json_member(value, name);
  return member && member->kind == JsonValue::Kind::Number ? member->number : fallback;
}

const JsonValue* json_array(const JsonValue& value, const std::string& name) {
  const auto* member = json_member(value, name);
  return member && member->kind == JsonValue::Kind::Array ? member : nullptr;
}

NumericObject::Kind numeric_kind(const std::string& value) {
  if (value == "scalar") return NumericObject::Kind::Scalar;
  if (value == "vector") return NumericObject::Kind::Vector;
  if (value == "matrix") return NumericObject::Kind::Matrix;
  throw std::runtime_error("evidence object kind must be scalar, vector, or matrix");
}

struct ExternalEvidenceCase {
  std::string operator_id;
  std::string source;
  Grid grid;
  NumericObject input, output;
  BoundaryPolicy boundary_policy{BoundaryPolicy::OneSided};
  std::string ordering{"z-major-y-x-components"};
};

const char* boundary_policy_name(BoundaryPolicy policy) {
  switch (policy) {
    case BoundaryPolicy::OneSided: return "one_sided";
    case BoundaryPolicy::Periodic: return "periodic";
    case BoundaryPolicy::Dirichlet: return "dirichlet";
    case BoundaryPolicy::Neumann: return "neumann";
  }
  return "one_sided";
}

const char* numeric_kind_name(NumericObject::Kind kind) {
  switch (kind) {
    case NumericObject::Kind::Scalar: return "scalar";
    case NumericObject::Kind::Vector: return "vector";
    case NumericObject::Kind::Matrix: return "matrix";
  }
  return "scalar";
}

void append_values_json(std::ostringstream& out, const NumericObject& object,
                        bool zero_values = false) {
  out << "[";
  for (std::size_t index = 0; index < object.values.size(); ++index) {
    if (index) out << ',';
    out << std::setprecision(17) << (zero_values ? 0.0 : object.values[index]);
  }
  out << "]";
}

void append_numeric_object_json(std::ostringstream& out, const NumericObject& object,
                               bool zero_values = false) {
  out << "{\"kind\":\"" << numeric_kind_name(object.kind)
      << "\",\"components\":" << object.components << ",\"values\":";
  append_values_json(out, object, zero_values);
  out << "}";
}

BoundaryPolicy parse_boundary_policy(const std::string& value) {
  if (value.empty() || value == "one_sided" || value == "onesided")
    return BoundaryPolicy::OneSided;
  if (value == "periodic") return BoundaryPolicy::Periodic;
  if (value == "dirichlet") return BoundaryPolicy::Dirichlet;
  if (value == "neumann") return BoundaryPolicy::Neumann;
  throw std::runtime_error("boundary_policy must be one_sided, periodic, dirichlet, or neumann");
}

bool same_grid(const NumericObject& actual, const NumericObject& expected) {
  return actual.grid.dimension == expected.grid.dimension &&
         actual.grid.nx == expected.grid.nx && actual.grid.ny == expected.grid.ny &&
         actual.grid.nz == expected.grid.nz &&
         std::abs(actual.grid.step - expected.grid.step) <=
             1e-12 * std::max(1.0, std::abs(expected.grid.step));
}

bool same_shape(const NumericObject& actual, const NumericObject& expected) {
  return same_grid(actual, expected) && actual.kind == expected.kind &&
         actual.components == expected.components &&
         actual.values.size() == expected.values.size();
}

bool all_finite(const NumericObject& object) {
  return std::all_of(object.values.begin(), object.values.end(),
                     [](double value) { return std::isfinite(value); });
}

void parse_numeric_object(const JsonValue& value, const Grid& grid, NumericObject& result,
                          const std::string& label) {
  result.kind = numeric_kind(json_string(value, "kind"));
  result.grid = grid;
  result.components = json_integer(value, "components", result.kind == NumericObject::Kind::Scalar ? 1 : grid.dimension);
  const auto* values = json_array(value, "values");
  if (!values || result.components <= 0)
    throw std::runtime_error(label + " requires a non-empty values array and positive components");
  const auto expected_size = static_cast<std::size_t>(grid.nx) * grid.ny * grid.nz * result.components;
  if (values->array.size() != expected_size)
    throw std::runtime_error(label + " values length does not match grid/components");
  result.values.reserve(expected_size);
  for (const auto& item : values->array) {
    if (item.kind != JsonValue::Kind::Number) throw std::runtime_error(label + " values must be numeric");
    result.values.push_back(item.number);
  }
}

ExternalEvidenceCase parse_evidence_case(const JsonValue& value) {
  ExternalEvidenceCase result;
  result.operator_id = json_string(value, "operator_id");
  result.source = json_string(value, "source");
  const auto* grid = json_member(value, "grid");
  const auto* input = json_member(value, "input");
  const auto* output = json_member(value, "output");
  if (result.operator_id.empty() || !grid || grid->kind != JsonValue::Kind::Object ||
      !input || input->kind != JsonValue::Kind::Object || !output || output->kind != JsonValue::Kind::Object)
    throw std::runtime_error("evidence case requires operator_id, grid, input, and output");
  result.grid.dimension = json_integer(*grid, "dimension", 3);
  result.grid.nx = json_integer(*grid, "nx");
  result.grid.ny = json_integer(*grid, "ny", result.grid.nx);
  result.grid.nz = json_integer(*grid, "nz", result.grid.ny);
  result.grid.step = json_double(*grid, "step");
  if (result.grid.dimension != 3 || result.grid.nx < 3 || result.grid.ny < 3 || result.grid.nz < 3 || result.grid.step <= 0)
    throw std::runtime_error("evidence grid must be 3D, at least 3x3x3, with positive step");
  result.boundary_policy = parse_boundary_policy(json_string(value, "boundary_policy"));
  result.ordering = json_string(value, "ordering");
  if (result.ordering.empty() || result.ordering == "cell-major" || result.ordering == "cell_major")
    result.ordering = "z-major-y-x-components";
  if (result.ordering != "z-major-y-x-components")
    throw std::runtime_error("evidence ordering must be z-major-y-x-components");
  parse_numeric_object(*input, result.grid, result.input, "input");
  parse_numeric_object(*output, result.grid, result.output, "output");
  if (!all_finite(result.input) || !all_finite(result.output))
    throw std::runtime_error("evidence input and output values must be finite");
  return result;
}

std::vector<ExternalEvidenceCase> read_evidence_cases(const std::string& path) {
  std::vector<std::filesystem::path> files;
  const std::filesystem::path root(path);
  if (std::filesystem::is_regular_file(root)) files.push_back(root);
  else if (std::filesystem::is_directory(root)) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
      if (entry.path().extension() == ".json") files.push_back(entry.path());
  } else throw std::runtime_error("evidence path does not exist: " + path);
  if (files.empty()) throw std::runtime_error("evidence path contains no JSON files: " + path);
  std::sort(files.begin(), files.end());
  std::vector<ExternalEvidenceCase> cases;
  for (const auto& file : files) {
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot read evidence file: " + file.string());
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    const auto document = JsonParser(text).parse();
    if (const auto* batch = json_array(document, "cases")) {
      for (const auto& item : batch->array) cases.push_back(parse_evidence_case(item));
    } else {
      cases.push_back(parse_evidence_case(document));
    }
  }
  return cases;
}

}  // namespace

const char* to_string(AuditSeverity severity) {
  switch (severity) {
    case AuditSeverity::Info: return "info";
    case AuditSeverity::Warning: return "warning";
    case AuditSeverity::Error: return "error";
  }
  return "unknown";
}

std::string export_external_evidence_template(const OperatorAuditConfig& config) {
  const auto operators = config.operator_ids.empty() ? pde_operator_profile() : config.operator_ids;
  const int resolution = std::max(8, config.max_resolution);
  const Grid grid{3, resolution, resolution, resolution, 1.0 / (resolution - 1)};
  std::ostringstream out;
  out << "{\"cases\":[";
  for (std::size_t index = 0; index < operators.size(); ++index) {
    if (index) out << ',';
    const auto reference = AnalyticReferenceSuite{}.make(operators[index], grid);
    if (reference.input.values.empty() || reference.expected.values.empty())
      throw std::runtime_error("no analytic evidence template is available for operator: " + operators[index]);
    out << "{\"operator_id\":\"" << utility::json_escape(operators[index])
        << "\",\"boundary_policy\":\"one_sided\""
        << ",\"ordering\":\"z-major-y-x-components\""
        << ",\"grid\":{\"dimension\":3,\"nx\":" << grid.nx
        << ",\"ny\":" << grid.ny << ",\"nz\":" << grid.nz
        << ",\"step\":" << std::setprecision(17) << grid.step << "}"
        << ",\"input\":";
    append_numeric_object_json(out, reference.input);
    out << ",\"output\":";
    append_numeric_object_json(out, reference.expected, true);
    out << "}";
  }
  out << "]}";
  return out.str();
}

std::vector<std::string> pde_operator_profile() {
  std::vector<std::string> result;
  for (const auto& pair : discretization_pairs()) {
    result.emplace_back(pair.continuous);
    result.emplace_back(pair.discrete);
  }
  return result;
}

bool OperatorAuditReport::passed() const {
  return std::none_of(findings.begin(), findings.end(), [&](const auto& finding) {
    return finding.severity == AuditSeverity::Error ||
           (fail_on_warning && finding.severity == AuditSeverity::Warning);
  });
}

std::string OperatorAuditReport::export_text() const {
  std::ostringstream out;
  const auto errors = std::count_if(findings.begin(), findings.end(), [](const auto& finding) {
    return finding.severity == AuditSeverity::Error;
  });
  const auto warnings = std::count_if(findings.begin(), findings.end(), [](const auto& finding) {
    return finding.severity == AuditSeverity::Warning;
  });
  out << "Profile: " << profile << "\n"
      << "Operators checked: " << operators.size() << "/" << expected_operators.size() << "\n"
      << "Missing profile operators: " << missing_operators.size() << "\n"
      << "Numerical checks: " << (numerical_checks_ran ? "enabled" : "disabled")
      << " (max_resolution=" << max_resolution << ")\n"
      << "Warning policy: " << (fail_on_warning ? "fail" : "report") << "\n"
      << "Status: " << (passed() ? "PASS" : "FAIL") << " errors=" << errors
      << " warnings=" << warnings << "\n";
  for (const auto& item : operators) {
    out << "- " << item.id << " | " << item.status << " | " << item.domain
        << " -> " << item.codomain << " | continuous=" << (item.continuous ? "yes" : "no")
        << " discrete=" << (item.discrete ? "yes" : "no")
        << " numerical=" << (item.numerical_checked ? "checked" : "not_checked") << "\n";
    for (const auto& finding : item.findings)
      out << "  " << to_string(finding.severity) << " " << finding.code << ": "
          << finding.message << "\n";
  }
  for (const auto& id : missing_operators)
    out << "- missing profile operator: " << id << "\n";
  out << "Discretization pairs: " << discretizations.size() << "\n";
  for (const auto& pair : discretizations) {
    out << "- " << pair.continuous_id << " <-> " << pair.discrete_id
        << " | " << pair.status << " | bridge=" << (pair.bridge_present ? "yes" : "no")
        << " | numerical=" << (pair.numerical_checked ? "checked" : "not_checked")
        << " | global_l2=" << pair.discrepancy.global.l2
        << " | global_rel=" << pair.discrepancy.global.relative
        << " | interior_l2=" << pair.discrepancy.interior.l2
        << " | interior_rel=" << pair.discrepancy.interior.relative
        << " | boundary_l2=" << pair.discrepancy.boundary.l2
        << " | boundary_rel=" << pair.discrepancy.boundary.relative
        << " | " << pair.note << "\n";
  }
  out << "External evidence cases: " << external_evidence.size() << "\n";
  for (const auto& evidence : external_evidence) {
    out << "- " << evidence.operator_id << " | " << evidence.status
        << " | source=" << evidence.source
        << " | boundary_policy=" << evidence.boundary_policy
        << " | ordering=" << evidence.ordering
        << " | input_reference=" << (evidence.input_matches_reference ? "yes" : "no")
        << " | analytic_global_rel=" << evidence.analytic_error.global.relative
        << " | backend_global_rel=" << evidence.backend_discrepancy.global.relative
        << " | " << evidence.message << "\n";
  }
  return out.str();
}

std::string OperatorAuditReport::export_json() const {
  std::ostringstream out;
  const auto errors = std::count_if(findings.begin(), findings.end(), [](const auto& finding) {
    return finding.severity == AuditSeverity::Error;
  });
  const auto warnings = std::count_if(findings.begin(), findings.end(), [](const auto& finding) {
    return finding.severity == AuditSeverity::Warning;
  });
  out << "{\"profile\":\"" << utility::json_escape(profile)
      << "\",\"passed\":" << (passed() ? "true" : "false")
      << ",\"operators_checked\":" << operators.size()
      << ",\"expected_operators\":" << expected_operators.size()
      << ",\"missing_operators\":[";
  for (std::size_t i = 0; i < missing_operators.size(); ++i) {
    if (i) out << ',';
    out << "\"" << utility::json_escape(missing_operators[i]) << "\"";
  }
  out << "],\"numerical_checks_ran\":" << (numerical_checks_ran ? "true" : "false")
      << ",\"max_resolution\":" << max_resolution
      << ",\"fail_on_warning\":" << (fail_on_warning ? "true" : "false")
      << ",\"errors\":" << errors << ",\"warnings\":" << warnings
      << ",\"operators\":[";
  for (std::size_t i = 0; i < operators.size(); ++i) {
    if (i) out << ',';
    const auto& item = operators[i];
    out << "{\"id\":\"" << utility::json_escape(item.id)
        << "\",\"name\":\"" << utility::json_escape(item.name)
        << "\",\"status\":\"" << utility::json_escape(item.status)
        << "\",\"domain\":\"" << utility::json_escape(item.domain)
        << "\",\"codomain\":\"" << utility::json_escape(item.codomain)
        << "\",\"continuous\":" << (item.continuous ? "true" : "false")
        << ",\"discrete\":" << (item.discrete ? "true" : "false")
        << ",\"numerical_supported\":" << (item.numerical_supported ? "true" : "false")
        << ",\"numerical_checked\":" << (item.numerical_checked ? "true" : "false")
        << ",\"confidence\":" << item.numerical.confidence
        << ",\"findings\":[";
    for (std::size_t j = 0; j < item.findings.size(); ++j) {
      if (j) out << ',';
      append_finding_json(out, item.findings[j]);
    }
    out << "]}";
  }
  out << "],\"discretizations\":[";
  for (std::size_t i = 0; i < discretizations.size(); ++i) {
    if (i) out << ',';
    const auto& pair = discretizations[i];
    out << "{\"continuous_id\":\"" << utility::json_escape(pair.continuous_id)
        << "\",\"discrete_id\":\"" << utility::json_escape(pair.discrete_id)
        << "\",\"status\":\"" << utility::json_escape(pair.status)
        << "\",\"bridge_present\":" << (pair.bridge_present ? "true" : "false")
        << ",\"numerical_checked\":" << (pair.numerical_checked ? "true" : "false")
        << ",\"global_l2\":" << pair.discrepancy.global.l2
        << ",\"global_relative\":" << pair.discrepancy.global.relative
        << ",\"interior_l2\":" << pair.discrepancy.interior.l2
        << ",\"interior_relative\":" << pair.discrepancy.interior.relative
        << ",\"boundary_l2\":" << pair.discrepancy.boundary.l2
        << ",\"boundary_relative\":" << pair.discrepancy.boundary.relative
        << ",\"note\":\"" << utility::json_escape(pair.note) << "\"}";
  }
  out << "],\"external_evidence\":[";
  for (std::size_t i = 0; i < external_evidence.size(); ++i) {
    if (i) out << ',';
    const auto& evidence = external_evidence[i];
    out << "{\"source\":\"" << utility::json_escape(evidence.source)
        << "\",\"operator_id\":\"" << utility::json_escape(evidence.operator_id)
        << "\",\"status\":\"" << utility::json_escape(evidence.status)
        << "\",\"boundary_policy\":\"" << utility::json_escape(evidence.boundary_policy)
        << "\",\"ordering\":\"" << utility::json_escape(evidence.ordering)
        << "\",\"input_matches_reference\":" << (evidence.input_matches_reference ? "true" : "false")
        << ",\"analytic_global_relative\":" << evidence.analytic_error.global.relative
        << ",\"backend_global_relative\":" << evidence.backend_discrepancy.global.relative
        << ",\"message\":\"" << utility::json_escape(evidence.message) << "\"}";
  }
  out << "],\"findings\":[";
  for (std::size_t i = 0; i < findings.size(); ++i) {
    if (i) out << ',';
    append_finding_json(out, findings[i]);
  }
  out << "]}";
  return out.str();
}

OperatorAuditReport OperatorConsistencyAuditor::audit(const atlas::Atlas& atlas,
                                                       const OperatorAuditConfig& config) const {
  OperatorAuditReport report;
  report.expected_operators = config.operator_ids.empty() ? pde_operator_profile() : config.operator_ids;
  report.max_resolution = std::max(8, config.max_resolution);
  report.fail_on_warning = config.fail_on_warning;
  const bool explicit_scope = !config.operator_ids.empty();

  for (const auto& id : report.expected_operators) {
    const auto* record = atlas.find(id);
    if (!record) {
      report.missing_operators.push_back(id);
      if (explicit_scope)
        add_global_finding(report, AuditSeverity::Error, "missing_operator",
                           "operator is not present in the Atlas: " + id,
                           "add the operator definition or remove it from the audit profile");
      continue;
    }

    OperatorAuditItem item;
    item.id = record->id;
    item.name = record->name;
    item.domain = record->signature.domain.id;
    item.codomain = record->signature.codomain.id;
    item.continuous = record->signature.continuous;
    item.discrete = record->signature.discrete;
    item.numerical_supported = record->numerical_supported;

    const auto* domain = atlas.find_space(item.domain);
    const auto* codomain = atlas.find_space(item.codomain);
    if (!domain || !codomain) {
      add_finding(report, item, AuditSeverity::Error, "missing_space",
                  "operator domain/codomain is not defined as a mathematical space",
                  "add both spaces before trusting this operator");
    } else {
      if (domain->dimension_explicit && codomain->dimension_explicit &&
          domain->dimension != codomain->dimension && item.id != "op.jacobian") {
        add_finding(report, item, AuditSeverity::Warning, "dimension_transition",
                    "domain and codomain dimensions differ; verify that this is intentional",
                    "declare the dimension-changing rule or correct the space metadata");
      }
      if (item.discrete && !domain->discrete)
        add_finding(report, item, AuditSeverity::Error, "discrete_domain_mismatch",
                    "discrete operator does not use a discrete domain space",
                    "mark the domain space as discrete or correct the operator signature");
      if (item.continuous && !domain->continuous)
        add_finding(report, item, AuditSeverity::Error, "continuous_domain_mismatch",
                    "continuous operator does not use a continuous domain space",
                    "mark the domain space as continuous or correct the operator signature");
    }

    if (item.id.rfind("discrete.", 0) == 0 && !item.discrete)
      add_finding(report, item, AuditSeverity::Error, "discrete_flag_missing",
                  "operator name indicates a discrete operator but signature.discrete is false",
                  "set the discrete signature flag explicitly");

    const bool numerical_backend_available = has_builtin_numerical_backend(item.id);
    if (config.run_numerics && (item.numerical_supported || numerical_backend_available)) {
      report.numerical_checks_ran = true;
      item.numerical_checked = true;
      item.numerical = NumericalTruthValidator{}.validate(item.id, report.max_resolution, config.seed);
      if (!item.numerical_supported && numerical_backend_available)
        add_finding(report, item, AuditSeverity::Warning, "numerical_support_undeclared",
                    "the repository has a numerical backend, but the Atlas does not declare numerical_supported",
                    "mark numerical_supported=true after reviewing the backend contract");
      const bool converged = !item.numerical.convergence.empty() &&
                             std::all_of(item.numerical.convergence.begin(), item.numerical.convergence.end(),
                                         [](const auto& convergence) { return convergence.passed; });
      if (!converged) {
        add_finding(report, item, AuditSeverity::Error, "numerical_consistency_failed",
                    item.numerical.confidence_explanation.empty()
                        ? "analytic reference or refinement check did not pass"
                        : item.numerical.confidence_explanation,
                    "inspect the operator implementation, boundary policy, and analytic reference");
      } else {
        add_finding(report, item, AuditSeverity::Info, "analytic_reference_match",
                    "analytic reference and refinement checks passed");
      }
    } else if (config.run_numerics) {
      add_finding(report, item, AuditSeverity::Warning, "numerical_backend_unavailable",
                  "operator has no numerical backend declared in the Atlas",
                  "implement a backend or keep this operator outside numerical claims");
    }

    if (const auto* pair = pair_for(item.id)) {
      const auto* continuous = atlas.find(pair->continuous);
      const auto* discrete = atlas.find(pair->discrete);
      if (continuous && discrete) {
        const auto* relation_record = item.id == pair->continuous ? continuous : discrete;
        const std::string target = item.id == pair->continuous ? pair->discrete : pair->continuous;
        const bool linked = item.id == pair->continuous
                                ? has_relation(*relation_record, atlas::RelationKind::DiscretizedBy, target) ||
                                      has_relation(*relation_record, atlas::RelationKind::DiscreteAnalog, target)
                                : has_relation(*continuous, atlas::RelationKind::DiscretizedBy, item.id) ||
                                      has_relation(*continuous, atlas::RelationKind::DiscreteAnalog, item.id);
        if (!linked)
          add_finding(report, item, AuditSeverity::Error, "missing_discretization_bridge",
                      "continuous/discrete operator pair has no declared bridge relation",
                      "add a discretized_by or discrete_analog relation with its validity condition");
        else
          add_finding(report, item, AuditSeverity::Info, "discretization_bridge_present",
                      "continuous/discrete bridge relation is present");
      }
    }

    item.status = status_for(item);
    report.operators.push_back(std::move(item));
  }

  for (const auto& pair : discretization_pairs()) {
    const auto* continuous = atlas.find(pair.continuous);
    const auto* discrete = atlas.find(pair.discrete);
    if (!continuous || !discrete) continue;
    DiscretizationAudit pair_report;
    pair_report.continuous_id = pair.continuous;
    pair_report.discrete_id = pair.discrete;
    pair_report.bridge_present = has_relation(*continuous, atlas::RelationKind::DiscretizedBy, pair.discrete) ||
                                 has_relation(*continuous, atlas::RelationKind::DiscreteAnalog, pair.discrete);
    if (!pair_report.bridge_present) {
      pair_report.status = "fail";
      pair_report.note = "bridge relation is missing";
      add_global_finding(report, AuditSeverity::Error, "missing_discretization_bridge",
                         std::string(pair.continuous) + " has no bridge to " + pair.discrete,
                         "add discretized_by or discrete_analog with its validity condition");
    } else if (config.run_numerics) {
      const Grid grid{3, report.max_resolution, report.max_resolution, report.max_resolution,
                      1.0 / (report.max_resolution - 1)};
      const auto reference = AnalyticReferenceSuite{}.make(pair.continuous, grid);
      const auto continuous_run = NumericalExecutor{}.apply(
          pair.continuous, reference.input, BoundaryPolicy::OneSided, config.seed);
      const auto discrete_run = NumericalExecutor{}.apply(
          pair.discrete, reference.input, BoundaryPolicy::OneSided, config.seed);
      if (continuous_run.supported && discrete_run.supported &&
          continuous_run.output.values.size() == discrete_run.output.values.size()) {
        pair_report.discrepancy = compare_regions(continuous_run.output, discrete_run.output);
        pair_report.numerical_checked = true;
        const bool finite = std::isfinite(pair_report.discrepancy.global.relative) &&
                            std::isfinite(pair_report.discrepancy.interior.relative) &&
                            std::isfinite(pair_report.discrepancy.boundary.relative);
        const bool within_budget = finite && pair_report.discrepancy.global.relative <= 0.25;
        const bool boundary_warning = finite && pair_report.discrepancy.boundary.relative > 0.25;
        pair_report.status = within_budget ? (boundary_warning ? "warning" : "pass") : "fail";
        pair_report.note = within_budget
                               ? (boundary_warning
                                      ? "global discrepancy is within 25%, but boundary discrepancy exceeds 25%"
                                      : "continuous/discrete discrepancy is within the 25% relative budget")
                               : "continuous/discrete discrepancy exceeds the 25% relative budget";
        if (!within_budget)
          add_global_finding(report, AuditSeverity::Error, "continuous_discrete_mismatch",
                             std::string(pair.continuous) + " and " + pair.discrete +
                                 " exceed the numerical discrepancy budget",
                             "inspect stencil, boundary policy, mesh scaling, and bridge assumptions");
        else if (boundary_warning)
          add_global_finding(report, AuditSeverity::Warning, "boundary_discrepancy_elevated",
                             std::string(pair.continuous) + " and " + pair.discrete +
                                 " differ at the boundary more than in the interior",
                             "review boundary policy and whether both operators use the same boundary convention");
      } else {
        pair_report.status = "fail";
        pair_report.note = "one side of the pair has no compatible numerical output";
        add_global_finding(report, AuditSeverity::Error, "incompatible_discretization_outputs",
                           std::string(pair.continuous) + " and " + pair.discrete +
                               " could not be compared numerically",
                           "implement compatible numerical backends for both operators");
      }
    } else {
      pair_report.status = "not_checked";
      pair_report.note = "numerical checks were disabled";
    }
    report.discretizations.push_back(std::move(pair_report));
  }

  if (!config.evidence_path.empty()) {
    try {
      const auto evidence_cases = read_evidence_cases(config.evidence_path);
      for (std::size_t index = 0; index < evidence_cases.size(); ++index) {
        const auto& evidence_case = evidence_cases[index];
        ExternalEvidenceAudit evidence;
        evidence.source = evidence_case.source.empty()
                              ? config.evidence_path + "#" + std::to_string(index + 1)
                              : evidence_case.source;
        evidence.operator_id = evidence_case.operator_id;
        const auto* record = atlas.find(evidence_case.operator_id);
        if (!record) {
          evidence.status = "fail";
          evidence.message = "operator is not present in the Atlas";
          add_global_finding(report, AuditSeverity::Error, "external_operator_missing",
                             evidence.operator_id + " from external evidence is not in the Atlas",
                             "add the operator to the Atlas or correct the evidence operator_id");
          report.external_evidence.push_back(std::move(evidence));
          continue;
        }
        const auto reference = AnalyticReferenceSuite{}.make(evidence.operator_id, evidence_case.grid);
        evidence.boundary_policy = boundary_policy_name(evidence_case.boundary_policy);
        evidence.ordering = evidence_case.ordering;
        const bool input_shape_matches = same_shape(evidence_case.input, reference.input);
        const auto input_error = input_shape_matches
                                     ? compare_norms(evidence_case.input, reference.input)
                                     : NormSummary{INFINITY, INFINITY, INFINITY, NormKind::Relative};
        evidence.input_matches_reference = input_shape_matches && all_finite(evidence_case.input) &&
                                           std::isfinite(input_error.relative) && input_error.relative <= 1e-9;
        const bool output_shape_matches = same_shape(evidence_case.output, reference.expected);
        if (output_shape_matches)
          evidence.analytic_error = compare_regions(evidence_case.output, reference.expected);
        else {
          evidence.analytic_error.global.max = evidence.analytic_error.global.l2 =
              evidence.analytic_error.global.relative = INFINITY;
        }
        const auto backend = NumericalExecutor{}.apply(evidence.operator_id, evidence_case.input,
                                                       evidence_case.boundary_policy, config.seed);
        if (backend.supported && output_shape_matches && same_shape(backend.output, evidence_case.output))
          evidence.backend_discrepancy = compare_regions(evidence_case.output, backend.output);
        else {
          evidence.backend_discrepancy.global.max = evidence.backend_discrepancy.global.l2 =
              evidence.backend_discrepancy.global.relative = INFINITY;
        }
        const bool analytic_match = std::isfinite(evidence.analytic_error.global.relative) &&
                                    evidence.analytic_error.global.relative <= 0.25;
        const bool backend_match = std::isfinite(evidence.backend_discrepancy.global.relative) &&
                                   evidence.backend_discrepancy.global.relative <= 0.25;
        if (!input_shape_matches) {
          evidence.status = "fail";
          evidence.message = "external input shape does not match the analytic reference field";
        } else if (!output_shape_matches) {
          evidence.status = "fail";
          evidence.message = "external output shape does not match the operator output contract";
        } else if (!evidence.input_matches_reference) {
          evidence.status = "fail";
          evidence.message = "external input does not match the declared analytic reference field";
        } else if (!analytic_match) {
          evidence.status = "fail";
          evidence.message = "external output exceeds the analytic-reference error budget";
        } else if (!backend_match) {
          evidence.status = "warning";
          evidence.message = "external output matches the analytic reference but differs from the built-in backend";
        } else {
          evidence.status = "pass";
          evidence.message = "external output matches the analytic reference and built-in backend budgets";
        }
        if (evidence.status == "fail")
          add_global_finding(report, AuditSeverity::Error, "external_evidence_failed",
                             evidence.operator_id + ": " + evidence.message,
                             "inspect the external solver field ordering, boundary policy, and mesh step");
        else if (evidence.status == "warning")
          add_global_finding(report, AuditSeverity::Warning, "external_backend_discrepancy",
                             evidence.operator_id + ": " + evidence.message,
                             "review whether the external scheme intentionally differs from the built-in stencil");
        report.external_evidence.push_back(std::move(evidence));
      }
    } catch (const std::exception& error) {
      add_global_finding(report, AuditSeverity::Error, "external_evidence_invalid", error.what(),
                         "provide a valid evidence JSON file or directory using the documented schema");
    }
  }

  if (config.strict_profile && !explicit_scope) {
    for (const auto& id : report.missing_operators)
      add_global_finding(report, AuditSeverity::Error, "incomplete_profile",
                         "required PDE profile operator is missing: " + id,
                         "load a complete PDE Atlas or provide a smaller explicit operator scope");
  }
  return report;
}

}  // namespace opforge::numerics

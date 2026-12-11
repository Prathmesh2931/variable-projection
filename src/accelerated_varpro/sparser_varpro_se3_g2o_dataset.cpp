#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cora_symforce {
namespace {

struct RawVertex {
    Pose3State pose;
    std::size_t source_line = 0;
};

struct RawEdge {
    SparserSE3G2oEdge edge;
};

std::vector<std::string> splitTokens(const std::string& line) {
    std::istringstream stream(line);
    std::vector<std::string> tokens;

    std::string token;
    while (stream >> token) {
        tokens.push_back(token);
    }

    return tokens;
}

std::string lineContext(
    const std::string& filepath,
    std::size_t line_number) {

    return filepath + ":" + std::to_string(line_number);
}

void requireTokenCount(
    const std::vector<std::string>& tokens,
    std::size_t expected,
    const std::string& context) {

    if (tokens.size() != expected) {
        throw std::runtime_error(
            context + ": expected " + std::to_string(expected) +
            " fields, got " + std::to_string(tokens.size()) + ".");
    }
}

std::int64_t parseId(
    const std::string& token,
    const std::string& context) {

    try {
        std::size_t parsed = 0;
        const long long value = std::stoll(token, &parsed);

        if (parsed != token.size()) {
            throw std::runtime_error("trailing characters");
        }

        return static_cast<std::int64_t>(value);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            context + ": invalid integer '" + token +
            "': " + error.what());
    }
}

double parseFiniteDouble(
    const std::string& token,
    const std::string& context) {

    try {
        std::size_t parsed = 0;
        const double value = std::stod(token, &parsed);

        if (parsed != token.size() || !std::isfinite(value)) {
            throw std::runtime_error(
                "value is incomplete or non-finite");
        }

        return value;
    } catch (const std::exception& error) {
        throw std::runtime_error(
            context + ": invalid floating-point value '" + token +
            "': " + error.what());
    }
}

Eigen::Quaterniond parseQuaternion(
    double qx,
    double qy,
    double qz,
    double qw,
    const std::string& context) {

    // g2o stores quaternion components in x, y, z, w order.
    // Eigen's constructor takes w, x, y, z.
    Eigen::Quaterniond quaternion(qw, qx, qy, qz);

    const double norm = quaternion.norm();

    if (!std::isfinite(norm) || norm <= 1e-12) {
        throw std::runtime_error(
            context + ": quaternion has invalid or near-zero norm.");
    }

    quaternion.normalize();
    return quaternion;
}

void validateInformationMatrix(
    const SparserSE3InformationMatrix& information,
    const SparserSE3G2oLoadOptions& options,
    const std::string& context) {

    if (!information.allFinite()) {
        throw std::runtime_error(
            context + ": information matrix contains non-finite values.");
    }

    if (options.allow_trace_projected_weights) {
        if (information.block<3, 3>(0, 0).trace() < 0.0 ||
            information.block<3, 3>(3, 3).trace() < 0.0) {
            throw std::runtime_error(
                context + ": negative diagonal trace in information matrix.");
        }
        return;
    }

    const double tau = information(0, 0);

    if (tau < 0.0) {
        throw std::runtime_error(
            context + ": translational information weight is negative.");
    }

    // Require Omega_tt = tau * I.
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const double expected =
                (row == col) ? tau : 0.0;

            const double actual = information(row, col);

            const double tolerance =
                options.absolute_tolerance +
                options.relative_tolerance *
                    std::max(std::abs(expected), std::abs(actual));

            if (std::abs(actual - expected) > tolerance) {
                throw std::runtime_error(
                    context + ": translational information block is not isotropic.");
            }
        }
    }

    // Require Omega_tr = 0.
    // The rotational block itself is unrestricted and preserved.
    for (int row = 0; row < 3; ++row) {
        for (int col = 3; col < 6; ++col) {
            const double row_diagonal =
                std::max(0.0, information(row, row));

            const double col_diagonal =
                std::max(0.0, information(col, col));

            const double scale =
                std::sqrt(row_diagonal * col_diagonal);

            const double tolerance =
                options.absolute_tolerance +
                options.relative_tolerance * scale;

            if (std::abs(information(row, col)) > tolerance) {
                throw std::runtime_error(
                    context + ": nonzero translation-rotation coupling.");
            }
        }
    }
}

SparserSE3InformationMatrix parseInformationMatrix(
    const std::vector<std::string>& tokens,
    const std::string& context) {

    SparserSE3InformationMatrix information =
        SparserSE3InformationMatrix::Zero();

    // g2o stores the 21 upper-triangular entries row-wise.
    std::size_t token_index = 10;

    for (int row = 0; row < 6; ++row) {
        for (int col = row; col < 6; ++col) {
            const double value =
                parseFiniteDouble(tokens[token_index++], context);

            information(row, col) = value;
            information(col, row) = value;
        }
    }

    return information;
}

}  // namespace

SparserSE3G2oDataset loadSparserSE3G2oDataset(
    const std::string& filepath,
    const SparserSE3G2oLoadOptions& options) {

    if (filepath.empty()) {
        throw std::invalid_argument(
            "SPARSER SE3 g2o loader: filepath must not be empty.");
    }

    if (!std::isfinite(options.relative_tolerance) ||
        !std::isfinite(options.absolute_tolerance) ||
        options.relative_tolerance < 0.0 ||
        options.absolute_tolerance < 0.0) {
        throw std::invalid_argument(
            "SPARSER SE3 g2o loader: tolerances must be finite "
            "and non-negative.");
    }

    std::ifstream input(filepath);

    if (!input.is_open()) {
        throw std::runtime_error(
            "SPARSER SE3 g2o loader: unable to open '" +
            filepath + "'.");
    }

    // Maps preserve original vertex IDs and produce deterministic
    // ascending-ID internal pose ordering.
    std::map<std::int64_t, RawVertex> raw_vertices;
    std::vector<RawEdge> raw_edges;
    std::set<std::int64_t> fixed_ids;

    std::string line;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;

        const std::vector<std::string> tokens = splitTokens(line);

        if (tokens.empty() || tokens[0].front() == '#') {
            continue;
        }

        const std::string context =
            lineContext(filepath, line_number);

        if (tokens[0] == "VERTEX_SE3:QUAT") {
            requireTokenCount(tokens, 9, context);

            const std::int64_t id =
                parseId(tokens[1], context);

            Pose3State pose;

            pose.t.x() = parseFiniteDouble(tokens[2], context);
            pose.t.y() = parseFiniteDouble(tokens[3], context);
            pose.t.z() = parseFiniteDouble(tokens[4], context);

            const Eigen::Quaterniond quaternion =
                parseQuaternion(
                    parseFiniteDouble(tokens[5], context),
                    parseFiniteDouble(tokens[6], context),
                    parseFiniteDouble(tokens[7], context),
                    parseFiniteDouble(tokens[8], context),
                    context);

            pose.R = quaternion.toRotationMatrix();

            const auto inserted =
                raw_vertices.emplace(
                    id,
                    RawVertex{pose, line_number});

            if (!inserted.second) {
                throw std::runtime_error(
                    context + ": duplicate vertex ID " +
                    std::to_string(id) + ".");
            }
        } else if (tokens[0] == "EDGE_SE3:QUAT") {
            requireTokenCount(tokens, 31, context);

            const std::int64_t source_i =
                parseId(tokens[1], context);

            const std::int64_t source_j =
                parseId(tokens[2], context);

            SparserSE3G2oEdge edge;

            edge.source_vertex_i = source_i;
            edge.source_vertex_j = source_j;
            edge.source_line = line_number;

            edge.measurement.t.x() =
                parseFiniteDouble(tokens[3], context);

            edge.measurement.t.y() =
                parseFiniteDouble(tokens[4], context);

            edge.measurement.t.z() =
                parseFiniteDouble(tokens[5], context);

            const Eigen::Quaterniond quaternion =
                parseQuaternion(
                    parseFiniteDouble(tokens[6], context),
                    parseFiniteDouble(tokens[7], context),
                    parseFiniteDouble(tokens[8], context),
                    parseFiniteDouble(tokens[9], context),
                    context);

            edge.measurement.R = quaternion.toRotationMatrix();

            edge.information =
                parseInformationMatrix(tokens, context);

            validateInformationMatrix(
                edge.information,
                options,
                context);

            // This dataset experiment performs translation-only
            // variable projection with rotations held fixed.
            //
            // The full rotational information block remains stored
            // in edge.information and is not approximated by kappa.
            if (options.allow_trace_projected_weights) {
                const Eigen::Matrix3d omega_tt = edge.information.block<3, 3>(0, 0);
                const double det_tt = omega_tt.determinant();
                if (std::isfinite(det_tt) && std::abs(det_tt) > 1e-18) {
                    const double tr_inv_tt = omega_tt.inverse().trace();
                    edge.measurement.tau = (tr_inv_tt > 1e-18)
                        ? (3.0 / tr_inv_tt)
                        : (omega_tt.trace() / 3.0);
                } else {
                    edge.measurement.tau = omega_tt.trace() / 3.0;
                }

                const Eigen::Matrix3d omega_rr = edge.information.block<3, 3>(3, 3);
                const double det_rr = omega_rr.determinant();
                if (std::isfinite(det_rr) && std::abs(det_rr) > 1e-18) {
                    const double tr_inv_rr = omega_rr.inverse().trace();
                    edge.measurement.kappa = (tr_inv_rr > 1e-18)
                        ? (3.0 / (2.0 * tr_inv_rr))
                        : (omega_rr.trace() / 6.0);
                } else {
                    edge.measurement.kappa = omega_rr.trace() / 6.0;
                }
            } else {
                edge.measurement.tau = edge.information(0, 0);
                edge.measurement.kappa = 0.0;
            }

            raw_edges.push_back(RawEdge{std::move(edge)});
        } else if (tokens[0] == "FIX") {
            requireTokenCount(tokens, 2, context);

            fixed_ids.insert(parseId(tokens[1], context));
        } else {
            throw std::runtime_error(
                context + ": unsupported g2o record type '" +
                tokens[0] + "'.");
        }
    }

    if (input.bad()) {
        throw std::runtime_error(
            "SPARSER SE3 g2o loader: I/O error while reading '" +
            filepath + "'.");
    }

    if (raw_vertices.empty()) {
        throw std::runtime_error(
            "SPARSER SE3 g2o loader: dataset contains no vertices.");
    }

    if (raw_edges.empty()) {
        throw std::runtime_error(
            "SPARSER SE3 g2o loader: dataset contains no edges.");
    }

    SparserSE3G2oDataset dataset;

    dataset.poses.reserve(raw_vertices.size());
    dataset.vertex_ids.reserve(raw_vertices.size());

    std::map<std::int64_t, std::size_t> index_by_id;

    for (const auto& entry : raw_vertices) {
        const std::int64_t id = entry.first;
        const std::size_t index = dataset.poses.size();

        dataset.vertex_ids.push_back(id);
        dataset.poses.push_back(entry.second.pose);

        index_by_id.emplace(id, index);
    }

    dataset.fixed_vertex_ids.assign(
        fixed_ids.begin(),
        fixed_ids.end());

    for (const std::int64_t fixed_id : dataset.fixed_vertex_ids) {
        if (index_by_id.find(fixed_id) == index_by_id.end()) {
            throw std::runtime_error(
                "SPARSER SE3 g2o loader: FIX references missing "
                "vertex ID " + std::to_string(fixed_id) + ".");
        }
    }

    dataset.edges.reserve(raw_edges.size());

    for (RawEdge& raw_edge : raw_edges) {
        SparserSE3G2oEdge& edge = raw_edge.edge;

        const auto i =
            index_by_id.find(edge.source_vertex_i);

        const auto j =
            index_by_id.find(edge.source_vertex_j);

        if (i == index_by_id.end() || j == index_by_id.end()) {
            throw std::runtime_error(
                filepath + ":" + std::to_string(edge.source_line) +
                ": edge references missing vertex ID(s) " +
                std::to_string(edge.source_vertex_i) + " and " +
                std::to_string(edge.source_vertex_j) + ".");
        }

        edge.measurement.i = i->second;
        edge.measurement.j = j->second;

        dataset.edges.push_back(std::move(edge));
    }

    return dataset;
}

}  // namespace cora_symforce

"""
Tests for data report generation.

Tests truth tables, pattern analysis, and experiment data reports.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import rule30, rule150, rule106, radius2_rule_d
from helpers import (
    ExperimentDataReport,
    get_truth_table_string,
    get_rule_info,
    analyze_pattern_frequencies,
    get_pattern_frequency_report,
)
from helpers.pattern_analysis import get_hidden_pattern_info


class TestTruthTable:
    """Test truth table generation."""

    def test_rule30_truth_table_radius1(self):
        """Rule 30 truth table should have 8 patterns."""
        table_str = get_truth_table_string(rule30, radius=1)

        assert "rule30" in table_str
        assert "radius=1" in table_str
        # Should have all 8 pattern IDs (0-7)
        for i in range(8):
            assert f"   {i:3d}" in table_str or f"{i}" in table_str

    def test_rule30_truth_table_with_hidden(self):
        """Hidden patterns should be marked."""
        hidden = [0, 3, 6]
        table_str = get_truth_table_string(rule30, radius=1, hidden_patterns=hidden)

        assert "HIDDEN" in table_str
        assert "visible" in table_str

    def test_radius2_truth_table(self):
        """Radius 2 rule should have 32 patterns."""
        table_str = get_truth_table_string(radius2_rule_d, radius=2)

        assert "radius=2" in table_str
        # Should mention 32 patterns
        assert "32" in table_str

    def test_get_rule_info_structure(self):
        """get_rule_info should return expected structure."""
        info = get_rule_info(rule30, radius=1)

        assert 'name' in info
        assert 'radius' in info
        assert 'num_patterns' in info
        assert 'formula' in info
        assert 'truth_table' in info
        assert 'output_distribution' in info

        assert info['name'] == 'rule30'
        assert info['radius'] == 1
        assert info['num_patterns'] == 8

    def test_rule_info_truth_table_values(self):
        """Truth table should have correct number of entries."""
        info = get_rule_info(rule30, radius=1)
        assert len(info['truth_table']) == 8

        info_r2 = get_rule_info(radius2_rule_d, radius=2)
        assert len(info_r2['truth_table']) == 32

    def test_output_distribution(self):
        """Output distribution should sum to num_patterns."""
        info = get_rule_info(rule30, radius=1)
        dist = info['output_distribution']

        assert dist['ones'] + dist['zeros'] == 8


class TestPatternAnalysis:
    """Test pattern frequency analysis."""

    def test_analyze_frequencies_structure(self):
        """analyze_pattern_frequencies should return expected structure."""
        analysis = analyze_pattern_frequencies(
            rule30, radius=1, num_samples=100, num_steps=2, width=21, seed=42
        )

        assert 'rule_name' in analysis
        assert 'radius' in analysis
        assert 'timestep_data' in analysis

        assert analysis['rule_name'] == 'rule30'
        assert analysis['num_samples'] == 100
        assert analysis['num_steps'] == 2

    def test_timestep_data_completeness(self):
        """Should have data for t=0 through t=num_steps."""
        num_steps = 3
        analysis = analyze_pattern_frequencies(
            rule30, radius=1, num_samples=50, num_steps=num_steps, width=21, seed=42
        )

        for t in range(num_steps + 1):
            assert f't{t}' in analysis['timestep_data']
            assert 'pattern_frequencies' in analysis['timestep_data'][f't{t}']

    def test_pattern_frequencies_sum_to_one(self):
        """Pattern frequencies at each timestep should sum to ~1."""
        analysis = analyze_pattern_frequencies(
            rule30, radius=1, num_samples=100, num_steps=2, width=21, seed=42
        )

        for t in range(3):
            freqs = analysis['timestep_data'][f't{t}']['pattern_frequencies']
            total = sum(f['frequency'] for f in freqs.values())
            assert abs(total - 1.0) < 0.01

    def test_frequency_report_format(self):
        """get_pattern_frequency_report should return formatted string."""
        report = get_pattern_frequency_report(
            rule30, radius=1, hidden_patterns=[0, 1],
            num_samples=50, num_steps=2, width=21, seed=42
        )

        assert isinstance(report, str)
        assert 'rule30' in report
        assert 'HIDDEN' in report
        assert 't=0' in report
        assert 't=1' in report


class TestHiddenPatternInfo:
    """Test hidden pattern information extraction."""

    def test_hidden_pattern_info_structure(self):
        """get_hidden_pattern_info should return expected structure."""
        info = get_hidden_pattern_info(rule30, radius=1, hidden_patterns=[0, 1, 2])

        assert 'hidden_patterns' in info
        assert 'visible_patterns' in info
        assert 'hidden_outputs' in info
        assert 'visible_outputs' in info
        assert 'num_hidden' in info
        assert 'num_visible' in info
        assert 'baselines' in info
        assert 'search_space_size' in info

    def test_hidden_visible_partition(self):
        """Hidden and visible should partition all patterns."""
        hidden = [0, 3, 5]
        info = get_hidden_pattern_info(rule30, radius=1, hidden_patterns=hidden)

        assert info['num_hidden'] == 3
        assert info['num_visible'] == 5
        assert set(info['hidden_patterns']) == set(hidden)
        assert len(set(info['visible_patterns']) & set(hidden)) == 0

    def test_search_space_size(self):
        """Search space should be 2^num_hidden."""
        for k in [1, 2, 4, 8]:
            hidden = list(range(k))
            info = get_hidden_pattern_info(rule30, radius=1, hidden_patterns=hidden)
            assert info['search_space_size'] == 2 ** k

    def test_baselines(self):
        """Baselines should be valid probabilities."""
        info = get_hidden_pattern_info(rule30, radius=1, hidden_patterns=[0, 1, 2])
        baselines = info['baselines']

        assert 'random' in baselines
        assert 'constant_best' in baselines
        assert 'constant_guess' in baselines

        assert baselines['random'] == 0.5
        assert 0 <= baselines['constant_best'] <= 1
        assert baselines['constant_guess'] in [0, 1]


class TestExperimentDataReport:
    """Test ExperimentDataReport class."""

    def test_report_creation(self):
        """Should create report without errors."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0, 1],
            num_steps=2,
            width=21,
        )

        assert report.rule_function is rule30
        assert report.radius == 1
        assert report.hidden_patterns == [0, 1]

    def test_get_truth_table(self):
        """get_truth_table should return formatted string."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0],
            num_steps=2,
            width=21,
        )

        table = report.get_truth_table()
        assert isinstance(table, str)
        assert 'rule30' in table

    def test_get_pattern_frequencies(self):
        """get_pattern_frequencies should return formatted string."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0],
            num_steps=2,
            width=21,
        )

        freq = report.get_pattern_frequencies(num_samples=50, seed=42)
        assert isinstance(freq, str)
        assert 't=' in freq

    def test_get_summary_structure(self):
        """get_summary should return structured dict."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0, 1],
            num_steps=2,
            width=21,
        )

        summary = report.get_summary()

        assert 'rule' in summary
        assert 'hidden_patterns' in summary
        assert 'visible_patterns' in summary
        assert 'baselines' in summary
        assert 'search_space' in summary
        assert 'training' in summary

    def test_generate_full_report(self):
        """generate_full_report should return comprehensive string."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0],
            num_steps=2,
            width=21,
        )

        full_report = report.generate_full_report(include_frequencies=False)

        assert 'EXPERIMENT DATA REPORT' in full_report
        assert 'RULE INFORMATION' in full_report
        assert 'HIDDEN PATTERN ANALYSIS' in full_report
        assert 'BASELINE ACCURACIES' in full_report
        assert 'TRAINING CONFIGURATION' in full_report

    def test_report_with_radius2(self):
        """Should work with radius 2 rules."""
        report = ExperimentDataReport(
            rule_function=radius2_rule_d,
            radius=2,
            hidden_patterns=list(range(8)),
            num_steps=2,
            width=21,
        )

        summary = report.get_summary()
        assert summary['rule']['num_patterns'] == 32
        assert summary['hidden_patterns']['count'] == 8

    def test_save_report(self, tmp_path):
        """save_report should create files."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_patterns=[0],
            num_steps=2,
            width=21,
        )

        output_dir = str(tmp_path / "test_report")
        report_path, summary_path = report.save_report(output_dir, include_frequencies=False)

        assert os.path.exists(report_path)
        assert os.path.exists(summary_path)
        assert report_path.endswith('.txt')
        assert summary_path.endswith('.json')


class TestHiddenPatternSets:
    """Test ExperimentDataReport with multiple hidden pattern sets."""

    def test_truth_table_shows_union_of_hidden_sets(self):
        """When using hidden_pattern_sets, truth table should mark all hidden patterns."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_pattern_sets=[[0], [3], [5]],
            num_steps=2,
            width=21,
        )

        table = report.get_truth_table()
        assert "HIDDEN" in table
        assert "Hidden patterns: 3" in table

    def test_truth_table_no_hidden_zero_with_sets(self):
        """Truth table should NOT say 'Hidden patterns: 0' when sets are provided."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_pattern_sets=[[0, 1], [2, 3]],
            num_steps=2,
            width=21,
        )

        table = report.get_truth_table()
        assert "Hidden patterns: 0" not in table
        assert "Hidden patterns: 4" in table

    def test_truth_table_marks_correct_patterns(self):
        """Each pattern in the union should be marked HIDDEN."""
        report = ExperimentDataReport(
            rule_function=rule30,
            radius=1,
            hidden_pattern_sets=[[0, 1], [1, 2]],
            num_steps=2,
            width=21,
        )

        table = report.get_truth_table()
        # Union is {0, 1, 2} = 3 hidden
        assert "Hidden patterns: 3" in table


class TestMultipleRules:
    """Test data reports work across different rules."""

    @pytest.mark.parametrize("rule_func,name", [
        (rule30, 'rule30'),
        (rule150, 'rule150'),
        (rule106, 'rule106'),
    ])
    def test_radius1_rules(self, rule_func, name):
        """All radius-1 rules should generate valid reports."""
        report = ExperimentDataReport(
            rule_function=rule_func,
            radius=1,
            hidden_patterns=[0],
            num_steps=2,
            width=21,
        )

        summary = report.get_summary()
        assert summary['rule']['name'] == name
        assert summary['rule']['num_patterns'] == 8

    def test_radius2_rule(self):
        """Radius-2 rule should generate valid report."""
        report = ExperimentDataReport(
            rule_function=radius2_rule_d,
            radius=2,
            hidden_patterns=list(range(8)),
            num_steps=2,
            width=21,
        )

        summary = report.get_summary()
        assert summary['rule']['num_patterns'] == 32


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

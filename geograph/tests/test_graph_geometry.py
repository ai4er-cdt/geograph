"""Regression tests for the geometry operations used in Binder."""
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from geograph import GeoGraph
from geograph.utils.rasterio_utils import polygonise
from geograph.visualisation.geoviewer import GeoGraphViewer


@pytest.fixture
def landscape():
    """Two squares separated by a strip longer than the travel distance."""
    return GeoGraph(
        gpd.GeoDataFrame(
            {"class_label": [1, 1, 2]},
            geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1), box(1, -5, 2, 5)],
            crs="EPSG:3857",
        )
    )


def test_graph_extent_and_components(landscape):
    assert landscape.bounds == [0, -5, 3, 5]
    assert landscape.get_graph_components().df.area.tolist() == [12]


@pytest.mark.parametrize("barriers, expected_edges", [([], 1), ([2], 0)])
def test_habitat_crossing(landscape, barriers, expected_edges):
    landscape.add_habitat("squares", [1], barriers, max_travel_distance=2)
    habitat = landscape.habitats["squares"].graph
    assert set(habitat) == {0, 1}
    assert habitat.number_of_edges() == expected_edges


def test_viewer_includes_edges_and_nodes(landscape):
    viewer = GeoGraphViewer()
    viewer.add_graph(landscape)
    layer = viewer.layer_dict["graphs"]["Graph"]["graph"]["layer"]
    assert layer.geo_dataframe.geom_type.value_counts().to_dict() == {
        "Point": 3,
        "LineString": 2,
    }


@pytest.mark.parametrize("connectivity, labels", [(4, [1, 1, 2, 2]), (8, [1, 2])])
def test_diagonal_connectivity(connectivity, labels):
    raster = np.array([[1, 2], [2, 1]], dtype=np.uint8)
    patches = polygonise(raster, connectivity=connectivity, crs="EPSG:3857")
    assert sorted(patches.class_label) == labels
    assert patches.area.sum() == 4
    assert patches.crs.to_epsg() == 3857

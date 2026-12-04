from types import SimpleNamespace
import torch
from liquid_collection.rss_terrain import sample_base_terrain,TerrainTravel


def test_grid_mapping_rows_columns_border_and_units():
    cfg=SimpleNamespace(terrain_length=8.,terrain_width=8.,num_rows=3,num_cols=5,
        border_size=2.,horizontal_scale=.5,vertical_scale=.01)
    # Independent plane z=.1*x+.2*y; include border and a final interpolation cell.
    x=torch.arange(57)*.5-2;y=torch.arange(89)*.5-2
    hf=(.1*x[:,None]+.2*y[None,:])/.01
    xy=torch.tensor([[1.,1.],[9.,9.],[17.,33.],[24.,1.],[-.1,1.],[1.,40.],[float('nan'),1.]])
    row,col,z,valid=sample_base_terrain(xy,hf,cfg)
    assert row.tolist()==[0,1,2,-1,-1,-1,-1]
    assert col.tolist()==[0,1,4,-1,-1,-1,-1]
    assert valid.tolist()==[True,True,True,False,False,False,False]
    torch.testing.assert_close(z[:3],.1*xy[:3,0]+.2*xy[:3,1])
    assert z[3:].isnan().all()


def test_pyramid_ascent_descent_in_one_tile_and_resets():
    cfg=SimpleNamespace(terrain_length=8.,terrain_width=8.,num_rows=3,num_cols=5,
        border_size=1.,horizontal_scale=.1,vertical_scale=.005)
    x=torch.arange(261)*.1-1;y=torch.arange(421)*.1-1
    hf=torch.minimum((4-(x[:,None]-4).abs()),(4-(y[None,:]-4).abs())).clamp_min(0)/.005
    travel=TerrainTravel(2,'cpu',.1,window_s=.5)
    for t in range(6):
        xy=torch.tensor([[1.+t*.1,4.],[6.+t*.1,4.]])
        rows,cols,h,valid=sample_base_terrain(xy,hf,cfg)
        result=travel.update(xy,h,valid)
        assert rows.tolist()==[0,0] and cols.tolist()==[0,0]
        if t<5:assert result['terrain_travel_class'].tolist()==[-1,-1]
    assert result['terrain_travel_class'].tolist()==[2,3]
    old=travel.valid[:,1].clone();travel.reset(torch.tensor([0]))
    assert torch.equal(old,travel.valid[:,1])
    result=travel.update(xy,h,valid)
    assert result['terrain_travel_class'][0]==-1 and result['terrain_travel_class'][1]==3


def test_surface_native_triangle_diagonal_not_bilinear():
    cfg=SimpleNamespace(terrain_length=1.,terrain_width=1.,num_rows=1,num_cols=1,
        border_size=0.,horizontal_scale=1.,vertical_scale=1.)
    hf=torch.tensor([[0.,0.],[0.,1.]])
    _,_,z,valid=sample_base_terrain(torch.tensor([[.75,.25],[.25,.75]]),hf,cfg)
    assert valid.all()
    torch.testing.assert_close(z,torch.tensor([.25,.25]))


def test_level_stationary_invalid_window_and_tile_crossing():
    travel=TerrainTravel(3,'cpu',.1,window_s=.5)
    for t in range(6):
        # First trajectory crosses x=8 without breaking the history.
        xy=torch.tensor([[7.8+t*.1,1.],[1.,1.],[t*.1,2.]])
        result=travel.update(xy,torch.zeros(3),torch.tensor([True,True,t!=2]))
    assert result['terrain_travel_class'].tolist()==[1,0,-1]
    torch.testing.assert_close(result['terrain_window_displacement_m'][:2],torch.tensor([.5,0.]))
